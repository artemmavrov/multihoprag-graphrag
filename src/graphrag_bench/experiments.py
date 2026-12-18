import json
import pickle
import time
from collections import defaultdict
from pathlib import Path

import mlflow
import numpy as np
from rich.console import Console

from graphrag_bench.bm25_index import BM25Index
from graphrag_bench.config import Settings, ensure_dirs
from graphrag_bench.data_loader import load_corpus, load_queries
from graphrag_bench.embeddings import BGEEmbedder
from graphrag_bench.graph_retriever import GraphPPRRetriever
from graphrag_bench.kg_builder import load_kg_artifacts
from graphrag_bench.metrics import compute_pareto_frontier, evaluate_predictions
from graphrag_bench.null_gate import NullQueryGate, extract_gate_features
from graphrag_bench.reranker import (
    CrossEncoderReranker,
    format_compressed_context,
    format_raw_context,
    select_diverse_multihop,
)
from graphrag_bench.tokens import count_tokens
from graphrag_bench.vector_store import QdrantStore

console = Console()


def _load_json(path: Path) -> list[dict] | dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _rrf_merge(
    ranked_lists: list[list[tuple[int, float]]], weights: list[float], k_rrf: int = 60
) -> list[tuple[int, float]]:
    scores: dict[int, float] = defaultdict(float)
    for rlist, w in zip(ranked_lists, weights, strict=True):
        if not rlist:
            continue
        vals = [s for _, s in rlist]
        s_min, s_max = min(vals), max(vals)
        denom = (s_max - s_min) if (s_max - s_min) > 1e-9 else 1.0
        for rank, (item_id, raw_s) in enumerate(rlist, start=1):
            norm_s = (raw_s - s_min) / denom if s_max > s_min else 1.0
            rrf_s = 1.0 / (k_rrf + rank)
            scores[item_id] += w * (0.6 * norm_s + 0.4 * rrf_s * k_rrf)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


def run_all_experiments(settings: Settings, nlp, force_rerank: bool = False) -> dict:
    ensure_dirs(settings)
    load_corpus(settings)
    queries = load_queries(settings)
    chunks_512: list[dict] = _load_json(settings.data_dir / "chunks_512.json")
    chunks_256: list[dict] = _load_json(settings.data_dir / "chunks_256_meta.json")
    facts: list[dict] = _load_json(settings.data_dir / "facts.json")
    raw_kg, dedup_kg, communities, kg_stats = load_kg_artifacts(settings.kg_dir)

    chunk512_map = {c["chunk_id"]: c for c in chunks_512}
    chunk256_map = {c["chunk_id"]: c for c in chunks_256}
    fact_map = {f["fact_id"]: f for f in facts}
    comm_map = {c["community_id"]: c for c in communities}

    article_to_chunks512: dict[int, list[dict]] = defaultdict(list)
    for c in chunks_512:
        article_to_chunks512[c["article_id"]].append(c)

    query_texts = [q["query"] for q in queries]
    q_vec_path = settings.embeddings_dir / "query_vecs.npy"
    q_ent_path = settings.embeddings_dir / "query_entity_vecs.npy"

    if not q_vec_path.exists() or not q_ent_path.exists():
        console.print("[cyan]Encoding queries on GPU...[/cyan]")
        embedder = BGEEmbedder(
            model_name=settings.embedding_model,
            device=settings.device,
            batch_size=settings.embed_batch_size,
        )
        query_vecs = embedder.encode_queries(query_texts, cache_path=q_vec_path)
        query_entity_vecs = embedder.encode_texts(query_texts, cache_path=q_ent_path)
        embedder.unload()
    else:
        query_vecs = np.load(q_vec_path)
        query_entity_vecs = np.load(q_ent_path)

    console.print("[cyan]Running batch Qdrant vector searches...[/cyan]")
    c512_vecs = np.load(settings.embeddings_dir / "c512.npy")
    c256_vecs = np.load(settings.embeddings_dir / "c256.npy")
    fact_vecs = np.load(settings.embeddings_dir / "facts.npy")
    ent_vecs = np.load(settings.embeddings_dir / "entities.npy")
    comm_vecs = np.load(settings.embeddings_dir / "communities.npy")

    t0 = time.perf_counter()
    with QdrantStore(settings.qdrant_path, settings.qdrant_url) as qdrant:
        q_c512_hits = qdrant.search_batch_fast(
            "chunks_512", query_vecs, [c["chunk_id"] for c in chunks_512], c512_vecs, limit=12
        )
        q_c256_hits = qdrant.search_batch_fast(
            "chunks_256_meta", query_vecs, [c["chunk_id"] for c in chunks_256], c256_vecs, limit=20
        )
        q_fact_hits = qdrant.search_batch_fast(
            "facts", query_vecs, [f["fact_id"] for f in facts], fact_vecs, limit=24
        )
        q_ent_hits = qdrant.search_batch_fast(
            "entities",
            query_entity_vecs,
            [e["entity_id"] for e in dedup_kg["entities"]],
            ent_vecs,
            limit=8,
        )
        q_comm_hits = qdrant.search_batch_fast(
            "communities", query_vecs, [c["community_id"] for c in communities], comm_vecs, limit=4
        )
    qdrant_ms_per_q = (time.perf_counter() - t0) * 1000.0 / max(1, len(queries))

    console.print("[cyan]Building BM25 lexical indices...[/cyan]")
    bm25_c256 = BM25Index([c["text"] for c in chunks_256], [c["chunk_id"] for c in chunks_256])
    bm25_facts = BM25Index([f["contextual_text"] for f in facts], [f["fact_id"] for f in facts])

    t_bm = time.perf_counter()
    bm25_c256_hits = bm25_c256.search_batch(query_texts, limit=20)
    bm25_fact_hits = bm25_facts.search_batch(query_texts, limit=24)
    bm25_ms_per_q = (time.perf_counter() - t_bm) * 1000.0 / max(1, len(queries))

    console.print("[cyan]Initializing Raw & Deduplicated Graph PPR retrievers...[/cyan]")
    raw_graph_ret = GraphPPRRetriever(
        raw_kg, facts, nlp, alpha=0.50, num_iters=15, use_hub_idf=False
    )
    dedup_graph_ret = GraphPPRRetriever(
        dedup_kg, facts, nlp, alpha=0.50, num_iters=15, use_hub_idf=True
    )

    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment(settings.mlflow_experiment_name)

    results: list[dict] = []
    saved_predictions: dict[str, list[dict]] = {}

    def _record_experiment(
        name: str,
        category: str,
        params: dict,
        preds: list[dict],
        k: int,
    ) -> dict:
        metrics = evaluate_predictions(queries, preds, k=k)
        record = {
            "name": name,
            "category": category,
            "params": params,
            **metrics,
        }
        results.append(record)
        with mlflow.start_run(run_name=name):
            mlflow.log_params({"category": category, "k": k, **params})
            flat_metrics = {
                "doc_recall": metrics["doc_recall"],
                "fact_recall": metrics["fact_recall"],
                "mrr": metrics["mrr"],
                "map": metrics["map"],
                "hit": metrics["hit"],
                "all_evidence_hit": metrics["all_evidence_hit"],
                "null_rejection_rate": metrics["null_rejection_rate"],
                "false_rejection_rate": metrics["false_rejection_rate"],
                "null_gate_f1": metrics["null_gate_f1"],
                "avg_context_tokens": metrics["avg_context_tokens"],
                "median_context_tokens": metrics["median_context_tokens"],
                "p95_context_tokens": metrics["p95_context_tokens"],
                "avg_latency_ms": metrics["avg_latency_ms"],
            }
            for qt, qm in metrics["by_question_type"].items():
                flat_metrics[f"{qt}_doc_recall"] = qm["doc_recall"]
                flat_metrics[f"{qt}_fact_recall"] = qm["fact_recall"]
                flat_metrics[f"{qt}_mrr"] = qm["mrr"]
                flat_metrics[f"{qt}_all_evidence_hit"] = qm["all_evidence_hit"]
            mlflow.log_metrics(flat_metrics)
        console.print(
            f"[green]{name}[/green] | DocR@{k}={metrics['doc_recall']:.4f} | "
            f"FactR@{k}={metrics['fact_recall']:.4f} | MRR={metrics['mrr']:.4f} | "
            f"Tokens={metrics['avg_context_tokens']:.1f} | "
            f"NullRej={metrics['null_rejection_rate']:.3f}"
        )
        return record

    for k_val, exp_name in (
        (6, "01_baseline_vector_chunks512_k6"),
        (10, "02_baseline_vector_chunks512_k10"),
    ):
        preds = []
        for hits in q_c512_hits:
            items = [chunk512_map[cid] for cid, _s, _p in hits[:k_val] if cid in chunk512_map]
            ctx, tok = format_raw_context(items)
            preds.append(
                {
                    "items": items,
                    "context": ctx,
                    "context_tokens": tok,
                    "abstained": False,
                    "latency_ms": qdrant_ms_per_q,
                }
            )
        if k_val == 6:
            saved_predictions[exp_name] = preds
        _record_experiment(
            exp_name,
            "Vector Baseline",
            {"index": "chunks_512", "retriever": "qdrant_dense"},
            preds,
            k_val,
        )

    preds_03 = []
    for hits in q_c256_hits:
        items = [chunk256_map[cid] for cid, _s, _p in hits[:6] if cid in chunk256_map]
        ctx, tok = format_raw_context(items)
        preds_03.append(
            {
                "items": items,
                "context": ctx,
                "context_tokens": tok,
                "abstained": False,
                "latency_ms": qdrant_ms_per_q,
            }
        )
    _record_experiment(
        "03_vector_chunks256_meta_k6",
        "Vector Meta",
        {"index": "chunks_256_meta", "retriever": "qdrant_dense"},
        preds_03,
        6,
    )

    preds_04 = []
    for hits in bm25_c256_hits:
        items = [chunk256_map[cid] for cid, _s in hits[:6] if cid in chunk256_map]
        ctx, tok = format_raw_context(items)
        preds_04.append(
            {
                "items": items,
                "context": ctx,
                "context_tokens": tok,
                "abstained": False,
                "latency_ms": bm25_ms_per_q,
            }
        )
    _record_experiment(
        "04_bm25_chunks256_meta_k6",
        "BM25",
        {"index": "chunks_256_meta", "retriever": "bm25"},
        preds_04,
        6,
    )

    preds_05 = []
    for d_hits, b_hits in zip(q_c256_hits, bm25_c256_hits, strict=True):
        merged = _rrf_merge([[(cid, s) for cid, s, _ in d_hits], b_hits], weights=[0.6, 0.4])
        items = [chunk256_map[cid] for cid, _ in merged[:6] if cid in chunk256_map]
        ctx, tok = format_raw_context(items)
        preds_05.append(
            {
                "items": items,
                "context": ctx,
                "context_tokens": tok,
                "abstained": False,
                "latency_ms": qdrant_ms_per_q + bm25_ms_per_q,
            }
        )
    _record_experiment(
        "05_hybrid_vector_bm25_rrf_k6",
        "Vector+BM25",
        {"index": "chunks_256_meta", "retriever": "dense_bm25_rrf"},
        preds_05,
        6,
    )

    preds_06 = []
    t_raw_g = time.perf_counter()
    for q_text in query_texts:
        res = raw_graph_ret.retrieve(q_text, entity_hits=None, seed_facts=None, limit=18)
        selected_chunks: list[dict] = []
        seen_cids: set[int] = set()
        for fid, _ in res["fact_hits"]:
            fact = fact_map.get(fid)
            if not fact:
                continue
            art_chunks = article_to_chunks512.get(fact["article_id"], [])
            matched_chunk = None
            snippet = fact["text"][:60]
            for ch in art_chunks:
                if snippet in ch["text"]:
                    matched_chunk = ch
                    break
            if matched_chunk is None and art_chunks:
                matched_chunk = art_chunks[0]
            if matched_chunk and matched_chunk["chunk_id"] not in seen_cids:
                seen_cids.add(matched_chunk["chunk_id"])
                selected_chunks.append(matched_chunk)
                if len(selected_chunks) >= 6:
                    break
        ctx, tok = format_raw_context(selected_chunks)
        preds_06.append(
            {
                "items": selected_chunks,
                "context": ctx,
                "context_tokens": tok,
                "abstained": False,
                "latency_ms": 0.0,
            }
        )
    raw_g_ms = (time.perf_counter() - t_raw_g) * 1000.0 / max(1, len(queries))
    for p in preds_06:
        p["latency_ms"] = raw_g_ms
    _record_experiment(
        "06_graphrag_pure_raw_k6",
        "Pure GraphRAG (Raw)",
        {"kg": "raw", "granularity": "chunks_512"},
        preds_06,
        6,
    )

    preds_07 = []
    t_dedup_g = time.perf_counter()
    pure_graph_outputs: list[dict] = []
    for q_text, e_hits in zip(query_texts, q_ent_hits, strict=True):
        res = dedup_graph_ret.retrieve(q_text, entity_hits=e_hits, seed_facts=None, limit=18)
        pure_graph_outputs.append(res)
        cands = [fact_map[fid] for fid, _ in res["fact_hits"] if fid in fact_map]
        selected = select_diverse_multihop(
            cands, k=6, max_per_article=2, source_hints=res["matched_sources"]
        )
        ctx, tok = format_compressed_context(
            selected, kg_triples=res["triples"], include_triples=True
        )
        preds_07.append(
            {
                "items": selected,
                "context": ctx,
                "context_tokens": tok,
                "abstained": False,
                "latency_ms": 0.0,
            }
        )
    dedup_g_ms = (time.perf_counter() - t_dedup_g) * 1000.0 / max(1, len(queries))
    for p in preds_07:
        p["latency_ms"] = dedup_g_ms + qdrant_ms_per_q * 0.25
    _record_experiment(
        "07_graphrag_pure_dedup_pruned_k6",
        "Pure GraphRAG (Dedup)",
        {"kg": "dedup", "granularity": "facts_pruned"},
        preds_07,
        6,
    )

    preds_08 = []
    for c_hits, g_out in zip(q_comm_hits, pure_graph_outputs, strict=True):
        comm_blocks: list[str] = []
        comm_fact_ids: list[int] = []
        comm_entity_names: set[str] = set()
        for cid, _s, _ in c_hits[:2]:
            comm = comm_map.get(cid)
            if comm:
                comm_blocks.append(comm["summary"])
                comm_fact_ids.extend(comm["fact_ids"])
                comm_entity_names.update(comm["top_entities"])
        comm_fact_set = set(comm_fact_ids)
        local_facts = [
            fact_map[fid]
            for fid, _ in g_out["fact_hits"]
            if fid in comm_fact_set and fid in fact_map
        ]
        if len(local_facts) < 4:
            for fid in comm_fact_ids:
                if fid in fact_map and fact_map[fid] not in local_facts:
                    local_facts.append(fact_map[fid])
                if len(local_facts) >= 4:
                    break
        selected = local_facts[:4]
        ctx_facts, _ = format_compressed_context(
            selected, kg_triples=g_out["triples"], include_triples=False
        )
        full_ctx = "\n\n".join(comm_blocks + ([ctx_facts] if ctx_facts else []))
        tok = count_tokens(full_ctx)
        preds_08.append(
            {
                "items": selected,
                "context": full_ctx,
                "context_tokens": tok,
                "abstained": False,
                "latency_ms": dedup_g_ms + qdrant_ms_per_q * 0.3,
            }
        )
    _record_experiment(
        "08_graphrag_community_k6",
        "Community GraphRAG",
        {"kg": "dedup_louvain", "granularity": "community_summaries"},
        preds_08,
        6,
    )

    console.print("[cyan]Running Seed-Assisted Hybrid Graph PPR across 2556 queries...[/cyan]")
    t_hyb = time.perf_counter()
    hybrid_graph_outputs: list[dict] = []
    for q_text, e_hits, d_hits in zip(query_texts, q_ent_hits, q_fact_hits, strict=True):
        seed_f = [(fid, score) for fid, score, _ in d_hits[:6]]
        res = dedup_graph_ret.retrieve(q_text, entity_hits=e_hits, seed_facts=seed_f, limit=24)
        hybrid_graph_outputs.append(res)
    hyb_ppr_ms = (time.perf_counter() - t_hyb) * 1000.0 / max(1, len(queries))

    preds_09 = []
    for d_hits, g_out in zip(q_fact_hits, hybrid_graph_outputs, strict=True):
        dense_list = [(fid, score) for fid, score, _ in d_hits]
        merged = _rrf_merge([dense_list, g_out["fact_hits"]], weights=[0.55, 0.45])
        cands = [fact_map[fid] for fid, _ in merged[:16] if fid in fact_map]
        selected = select_diverse_multihop(
            cands, k=6, max_per_article=2, source_hints=g_out["matched_sources"]
        )
        ctx, tok = format_compressed_context(
            selected, kg_triples=g_out["triples"], include_triples=True
        )
        preds_09.append(
            {
                "items": selected,
                "context": ctx,
                "context_tokens": tok,
                "abstained": False,
                "latency_ms": hyb_ppr_ms + qdrant_ms_per_q,
            }
        )
    _record_experiment(
        "09_hybrid_graph_vector_pruned_k6",
        "Hybrid Graph+Vector",
        {"kg": "dedup", "fusion": "graph_ppr+dense"},
        preds_09,
        6,
    )

    preds_10 = []
    three_way_pools: list[list[tuple[int, float]]] = []
    for d_hits, b_hits, g_out in zip(
        q_fact_hits, bm25_fact_hits, hybrid_graph_outputs, strict=True
    ):
        dense_list = [(fid, score) for fid, score, _ in d_hits]
        merged = _rrf_merge([dense_list, g_out["fact_hits"], b_hits], weights=[0.42, 0.35, 0.23])
        three_way_pools.append(merged[:20])
        cands = [fact_map[fid] for fid, _ in merged[:16] if fid in fact_map]
        selected = select_diverse_multihop(
            cands, k=6, max_per_article=2, source_hints=g_out["matched_sources"]
        )
        ctx, tok = format_compressed_context(
            selected, kg_triples=g_out["triples"], include_triples=True
        )
        preds_10.append(
            {
                "items": selected,
                "context": ctx,
                "context_tokens": tok,
                "abstained": False,
                "latency_ms": hyb_ppr_ms + qdrant_ms_per_q + bm25_ms_per_q,
            }
        )
    _record_experiment(
        "10_hybrid_graph_vector_bm25_pruned_k6",
        "3-Way Hybrid",
        {"kg": "dedup", "fusion": "graph_ppr+dense+bm25"},
        preds_10,
        6,
    )

    rerank_cache_path = settings.embeddings_dir / "rerank_scores_pool20.pkl"
    if rerank_cache_path.exists() and not force_rerank:
        console.print("[cyan]Loading cached Cross-Encoder reranker scores...[/cyan]")
        with rerank_cache_path.open("rb") as f:
            rerank_cache = pickle.load(f)
        rerank_ms_per_q = float(rerank_cache.get("rerank_ms_per_q", 25.0))
        all_reranked_lists: list[list[tuple[int, float]]] = rerank_cache["ranked"]
    else:
        console.print("[cyan]Running Cross-Encoder reranker on GPU (fp16)...[/cyan]")
        pairs: list[tuple[str, str]] = []
        pair_slices: list[tuple[int, int]] = []
        pool_ids_per_q: list[list[int]] = []

        for q_text, pool in zip(query_texts, three_way_pools, strict=True):
            fids = [fid for fid, _ in pool if fid in fact_map]
            pool_ids_per_q.append(fids)
            start_idx = len(pairs)
            for fid in fids:
                pairs.append((q_text, fact_map[fid]["contextual_text"]))
            pair_slices.append((start_idx, len(pairs)))

        reranker = CrossEncoderReranker(
            model_name=settings.reranker_model,
            device=settings.device,
            batch_size=settings.rerank_batch_size,
            max_length=256,
        )
        t_rr = time.perf_counter()
        all_scores = reranker.score_pairs(pairs)
        rerank_ms_per_q = (time.perf_counter() - t_rr) * 1000.0 / max(1, len(queries))
        reranker.unload()

        all_reranked_lists = []
        for fids, (s_idx, e_idx) in zip(pool_ids_per_q, pair_slices, strict=True):
            q_scores = all_scores[s_idx:e_idx]
            paired = sorted(zip(fids, q_scores, strict=True), key=lambda x: x[1], reverse=True)
            all_reranked_lists.append(paired)

        with rerank_cache_path.open("wb") as f:
            pickle.dump({"ranked": all_reranked_lists, "rerank_ms_per_q": rerank_ms_per_q}, f)

    base_latency_ms = hyb_ppr_ms + qdrant_ms_per_q + bm25_ms_per_q + rerank_ms_per_q
    gate_features_list: list[list[float]] = []
    for rr_list, d_hits, g_out in zip(
        all_reranked_lists, q_fact_hits, hybrid_graph_outputs, strict=True
    ):
        rr_scores = [s for _, s in rr_list]
        d_scores = [s for _, s, _ in d_hits]
        g_scores = [s for _, s in g_out["fact_hits"]]
        gate_features_list.append(extract_gate_features(rr_scores, d_scores, g_scores))
    gate_features = np.asarray(gate_features_list, dtype=np.float64)
    is_null_arr = np.asarray(
        [1 if q["question_type"] == "null_query" else 0 for q in queries], dtype=np.int64
    )

    reranked_preds_by_k: dict[int, list[dict]] = {}
    for k_val, exp_name in (
        (4, "11_hybrid_graph_rerank_diverse_k4"),
        (6, "12_hybrid_graph_rerank_diverse_k6"),
        (10, "13_hybrid_graph_rerank_diverse_k10"),
    ):
        preds = []
        for rr_list, g_out in zip(all_reranked_lists, hybrid_graph_outputs, strict=True):
            cands = [fact_map[fid] for fid, _ in rr_list if fid in fact_map]
            selected = select_diverse_multihop(
                cands, k=k_val, max_per_article=2, source_hints=g_out["matched_sources"]
            )
            ctx, tok = format_compressed_context(
                selected, kg_triples=g_out["triples"], include_triples=True
            )
            preds.append(
                {
                    "items": selected,
                    "context": ctx,
                    "context_tokens": tok,
                    "abstained": False,
                    "latency_ms": base_latency_ms,
                    "triples": g_out["triples"],
                    "matched_entities": g_out["matched_entities"],
                    "matched_sources": g_out["matched_sources"],
                }
            )
        reranked_preds_by_k[k_val] = preds
        _record_experiment(
            exp_name,
            "Hybrid Graph+Rerank",
            {"kg": "dedup", "fusion": "3way+cross_encoder+diversity"},
            preds,
            k_val,
        )

    null_curve_data: dict = {}
    for k_val, exp_name in (
        (4, "14_pareto_champion_k4_nullgate"),
        (6, "15_pareto_champion_k6_nullgate"),
        (10, "16_pareto_champion_k10_nullgate"),
    ):
        base_preds = reranked_preds_by_k[k_val]
        tok_arr = np.asarray([p["context_tokens"] for p in base_preds], dtype=np.float64)
        gate = NullQueryGate(min_non_null_retention=0.95)
        gate_res = gate.fit_oof_and_select(
            gate_features, is_null_arr, tok_arr, n_splits=5, random_state=settings.random_seed
        )
        oof_abstain = gate_res["oof_abstain"]
        oof_probs = gate_res["oof_probs"]

        preds = []
        for idx, (bp, abst) in enumerate(zip(base_preds, oof_abstain, strict=True)):
            if bool(abst):
                preds.append(
                    {
                        "items": [],
                        "context": "Insufficient information.",
                        "context_tokens": 0,
                        "abstained": True,
                        "null_prob": float(oof_probs[idx]),
                        "latency_ms": base_latency_ms,
                        "triples": bp["triples"],
                        "matched_entities": bp["matched_entities"],
                        "matched_sources": bp["matched_sources"],
                    }
                )
            else:
                preds.append({**bp, "abstained": False, "null_prob": float(oof_probs[idx])})

        if k_val == 6:
            saved_predictions[exp_name] = preds
            null_curve_data = {
                "best_threshold": gate_res["best_threshold"],
                "sweep": gate_res["sweep"],
            }
            with (settings.kg_dir / "null_gate.pkl").open("wb") as f:
                pickle.dump(gate, f)

        _record_experiment(
            exp_name,
            "Pareto Champion (Graph+NullGate)",
            {
                "kg": "dedup",
                "fusion": "3way+cross_encoder+diversity+null_gate",
                "gate_threshold": gate_res["best_threshold"],
            },
            preds,
            k_val,
        )

    frontier_recall = compute_pareto_frontier(
        results, x_key="avg_context_tokens", y_key="doc_recall"
    )
    frontier_mrr = compute_pareto_frontier(results, x_key="avg_context_tokens", y_key="mrr")

    summary_payload = {
        "kg_stats": kg_stats,
        "experiments": results,
        "pareto_doc_recall": [r["name"] for r in frontier_recall],
        "pareto_mrr": [r["name"] for r in frontier_mrr],
    }
    (settings.artifacts_dir / "experiment_results.json").write_text(
        json.dumps(summary_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (settings.artifacts_dir / "null_gate_curve.json").write_text(
        json.dumps(null_curve_data, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    _save_demo_cases(
        queries=queries,
        baseline_preds=saved_predictions["01_baseline_vector_chunks512_k6"],
        champion_preds=saved_predictions["15_pareto_champion_k6_nullgate"],
        out_path=settings.artifacts_dir / "demo_cases.json",
    )

    return summary_payload


def _save_demo_cases(
    queries: list[dict],
    baseline_preds: list[dict],
    champion_preds: list[dict],
    out_path: Path,
) -> None:
    demo: dict[str, dict] = {}
    target_types = ("inference_query", "comparison_query", "temporal_query", "null_query")
    for qt in target_types:
        best_idx = None
        for idx, q in enumerate(queries):
            if q["question_type"] != qt:
                continue
            c_pred = champion_preds[idx]
            if qt == "null_query":
                if c_pred["abstained"]:
                    best_idx = idx
                    break
            else:
                gt_urls = {ev["url"] for ev in q["evidence_list"] if ev.get("url")}
                c_urls = {it["url"] for it in c_pred["items"]}
                if not c_pred["abstained"] and gt_urls.issubset(c_urls):
                    best_idx = idx
                    break
        if best_idx is None:
            for idx, q in enumerate(queries):
                if q["question_type"] == qt:
                    best_idx = idx
                    break
        if best_idx is not None:
            q = queries[best_idx]
            b_pred = baseline_preds[best_idx]
            c_pred = champion_preds[best_idx]
            demo[qt] = {
                "query_id": q["query_id"],
                "question_type": qt,
                "query": q["query"],
                "expected_answer": q["answer"],
                "ground_truth_sources": list(
                    dict.fromkeys(ev["source"] for ev in q["evidence_list"])
                ),
                "baseline": {
                    "context_tokens": b_pred["context_tokens"],
                    "sources": list(dict.fromkeys(it["source"] for it in b_pred["items"])),
                    "preview": b_pred["context"][:450],
                },
                "champion": {
                    "context_tokens": c_pred["context_tokens"],
                    "abstained": c_pred["abstained"],
                    "null_prob": round(c_pred.get("null_prob", 0.0), 4),
                    "sources": list(dict.fromkeys(it["source"] for it in c_pred["items"])),
                    "matched_entities": c_pred.get("matched_entities", [])[:6],
                    "kg_triples": c_pred.get("triples", []),
                    "context": c_pred["context"][:700],
                },
            }
    out_path.write_text(json.dumps(demo, ensure_ascii=False, indent=2), encoding="utf-8")
