import json
import pickle

import spacy
import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from graphrag_bench.bm25_index import BM25Index
from graphrag_bench.chunking import build_chunks_256_meta, build_chunks_512, build_facts
from graphrag_bench.config import Settings, ensure_dirs
from graphrag_bench.data_loader import download_dataset, load_corpus
from graphrag_bench.embeddings import BGEEmbedder
from graphrag_bench.experiments import _rrf_merge, run_all_experiments
from graphrag_bench.graph_retriever import GraphPPRRetriever
from graphrag_bench.kg_builder import build_knowledge_graphs, load_kg_artifacts
from graphrag_bench.null_gate import extract_gate_features
from graphrag_bench.reranker import (
    CrossEncoderReranker,
    format_compressed_context,
    select_diverse_multihop,
)
from graphrag_bench.vector_store import QdrantStore
from graphrag_bench.visualization import generate_all_visualizations

app = typer.Typer(no_args_is_help=True, add_completion=False)
console = Console()


def _load_spacy(model_name: str):
    return spacy.load(model_name)


@app.command()
def download() -> None:
    settings = Settings()
    corpus, queries = download_dataset(settings)
    console.print(
        f"[green]Downloaded MultiHopRAG successfully:[/green] "
        f"{len(corpus)} articles, {len(queries)} queries saved to {settings.raw_dir}"
    )


@app.command()
def index(
    rebuild_all: bool = typer.Option(False, help="Rebuild all chunks and Qdrant collections"),
) -> None:
    settings = Settings()
    ensure_dirs(settings)
    corpus = load_corpus(settings)
    nlp = _load_spacy(settings.spacy_model)

    c512_path = settings.data_dir / "chunks_512.json"
    c256_path = settings.data_dir / "chunks_256_meta.json"
    facts_path = settings.data_dir / "facts.json"

    if not rebuild_all and c512_path.exists() and c256_path.exists() and facts_path.exists():
        console.print("[cyan]Loading existing chunks and facts...[/cyan]")
        chunks_512 = json.loads(c512_path.read_text(encoding="utf-8"))
        chunks_256 = json.loads(c256_path.read_text(encoding="utf-8"))
        facts = json.loads(facts_path.read_text(encoding="utf-8"))
    else:
        console.print("[cyan]Building chunked baselines and sentence-level facts...[/cyan]")
        chunks_512 = build_chunks_512(corpus)
        chunks_256 = build_chunks_256_meta(corpus)
        facts = build_facts(corpus, nlp)
        c512_path.write_text(json.dumps(chunks_512, ensure_ascii=False), encoding="utf-8")
        c256_path.write_text(json.dumps(chunks_256, ensure_ascii=False), encoding="utf-8")
        facts_path.write_text(json.dumps(facts, ensure_ascii=False), encoding="utf-8")

    console.print(
        f"[green]Chunking ready:[/green] chunks_512={len(chunks_512)}, "
        f"chunks_256_meta={len(chunks_256)}, facts={len(facts)}"
    )

    for stale_cache in ("entities.npy", "communities.npy", "rerank_scores_pool20.pkl"):
        p = settings.embeddings_dir / stale_cache
        if p.exists():
            p.unlink()

    embedder = BGEEmbedder(
        model_name=settings.embedding_model,
        device=settings.device,
        batch_size=settings.embed_batch_size,
    )

    console.print(
        "[cyan]Building Raw & Deduplicated Knowledge Graphs + Louvain Communities...[/cyan]"
    )
    stats = build_knowledge_graphs(corpus, facts, nlp, embedder, settings.kg_dir)
    _raw_kg, dedup_kg, communities, _ = load_kg_artifacts(settings.kg_dir)

    console.print("[cyan]Encoding collections with BGE on GPU (fp16)...[/cyan]")
    c512_vecs = embedder.encode_passages(
        [c["text"] for c in chunks_512], cache_path=settings.embeddings_dir / "c512.npy"
    )
    c256_vecs = embedder.encode_passages(
        [c["text"] for c in chunks_256], cache_path=settings.embeddings_dir / "c256.npy"
    )
    fact_vecs = embedder.encode_passages(
        [f["contextual_text"] for f in facts], cache_path=settings.embeddings_dir / "facts.npy"
    )
    ent_vecs = embedder.encode_texts(
        [e["name"] for e in dedup_kg["entities"]],
        cache_path=settings.embeddings_dir / "entities.npy",
    )
    comm_vecs = embedder.encode_passages(
        [c["summary"] for c in communities], cache_path=settings.embeddings_dir / "communities.npy"
    )
    embedder.unload()

    console.print("[cyan]Indexing vector collections into Qdrant...[/cyan]")
    with QdrantStore(settings.qdrant_path, settings.qdrant_url) as qdrant:
        if rebuild_all or qdrant.collection_count("chunks_512") != len(chunks_512):
            qdrant.recreate_collection("chunks_512", dim=c512_vecs.shape[1])
            qdrant.upsert_vectors(
                "chunks_512",
                [c["chunk_id"] for c in chunks_512],
                c512_vecs,
                [
                    {"article_id": c["article_id"], "url": c["url"], "source": c["source"]}
                    for c in chunks_512
                ],
            )

        if rebuild_all or qdrant.collection_count("chunks_256_meta") != len(chunks_256):
            qdrant.recreate_collection("chunks_256_meta", dim=c256_vecs.shape[1])
            qdrant.upsert_vectors(
                "chunks_256_meta",
                [c["chunk_id"] for c in chunks_256],
                c256_vecs,
                [
                    {"article_id": c["article_id"], "url": c["url"], "source": c["source"]}
                    for c in chunks_256
                ],
            )

        if rebuild_all or qdrant.collection_count("facts") != len(facts):
            qdrant.recreate_collection("facts", dim=fact_vecs.shape[1])
            qdrant.upsert_vectors(
                "facts",
                [f["fact_id"] for f in facts],
                fact_vecs,
                [
                    {"article_id": f["article_id"], "url": f["url"], "source": f["source"]}
                    for f in facts
                ],
            )

        qdrant.recreate_collection("entities", dim=ent_vecs.shape[1])
        qdrant.upsert_vectors(
            "entities",
            [e["entity_id"] for e in dedup_kg["entities"]],
            ent_vecs,
            [
                {"name": e["name"], "label": e["label"], "freq": e["freq"]}
                for e in dedup_kg["entities"]
            ],
        )

        qdrant.recreate_collection("communities", dim=comm_vecs.shape[1])
        qdrant.upsert_vectors(
            "communities",
            [c["community_id"] for c in communities],
            comm_vecs,
            [{"community_id": c["community_id"], "size": c["size"]} for c in communities],
        )

    console.print(
        f"[green]Indexing finished![/green] Entities: {stats['raw_entities_count']} -> "
        f"{stats['dedup_entities_count']} (-{stats['entity_reduction_pct']}%), "
        f"KG Tokens: {stats['raw_kg_serialization_tokens']} -> "
        f"{stats['dedup_kg_serialization_tokens']} "
        f"(-{stats['kg_token_savings_pct']}%), "
        f"LLM Indexing Tokens: {stats['llm_indexing_tokens']}"
    )


@app.command()
def evaluate(
    force_rerank: bool = typer.Option(False, help="Recompute Cross-Encoder scores"),
) -> None:
    settings = Settings()
    nlp = _load_spacy(settings.spacy_model)
    summary = run_all_experiments(settings, nlp, force_rerank=force_rerank)
    _raw_kg, dedup_kg, _comm, _stats = load_kg_artifacts(settings.kg_dir)
    plots = generate_all_visualizations(settings, dedup_kg=dedup_kg)
    pareto_str = ", ".join(summary["pareto_doc_recall"])
    console.print(
        f"[green]Evaluation & MLflow logging complete.[/green] "
        f"Pareto frontier (DocRecall): {pareto_str}"
    )
    console.print(f"[green]Generated artifacts:[/green] {[p.name for p in plots]}")


@app.command(name="inspect-kg")
def inspect_kg() -> None:
    settings = Settings()
    _raw_kg, dedup_kg, communities, stats = load_kg_artifacts(settings.kg_dir)

    table = Table(title="Knowledge Graph & Indexing Token Accounting (MultiHopRAG)")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="bold white")
    for k, v in stats.items():
        table.add_row(k, f"{v:,}" if isinstance(v, int) else str(v))
    console.print(table)

    top_ents = sorted(dedup_kg["entities"], key=lambda e: e["freq"], reverse=True)[:15]
    ent_table = Table(title="Top 15 Canonical Entities After 3-Stage Deduplication")
    ent_table.add_column("Entity Name", style="green")
    ent_table.add_column("Type", style="yellow")
    ent_table.add_column("Mentions", justify="right")
    for e in top_ents:
        ent_table.add_row(e["name"], e["label"], str(e["freq"]))
    console.print(ent_table)

    triple_table = Table(title="Sample Extracted SVO Relations & Top Communities")
    triple_table.add_column("SVO Triple (Subject | Predicate | Object)", style="magenta")
    for s, p, o in dedup_kg["svo_triples"][:10]:
        triple_table.add_row(f"({s}, {p}, {o})")
    console.print(triple_table)

    if communities:
        console.print(
            Panel(
                communities[0]["summary"],
                title=f"Sample Louvain Community (N={communities[0]['size']} entities)",
            )
        )


@app.command()
def demo() -> None:
    settings = Settings()
    demo_path = settings.artifacts_dir / "demo_cases.json"
    if not demo_path.exists():
        raise FileNotFoundError(
            "Run `graphrag evaluate` first to generate artifacts/demo_cases.json"
        )
    cases = json.loads(demo_path.read_text(encoding="utf-8"))

    for qt, case in cases.items():
        table = Table(title=f"Live Defense Comparison | Query Type: {qt} (ID={case['query_id']})")
        table.add_column("System", style="cyan", width=26)
        table.add_column("Tokens", justify="right", width=10)
        table.add_column("Retrieved Sources / Status", style="green", width=36)
        table.add_column("Context Preview / KG Triples", style="white")

        base = case["baseline"]
        champ = case["champion"]
        table.add_row(
            "Vanilla Vector RAG (512)",
            str(base["context_tokens"]),
            ", ".join(base["sources"]),
            base["preview"][:240] + "...",
        )
        champ_status = (
            f"ABSTAINED (p_null={champ['null_prob']:.3f}) -> Insufficient information."
            if champ["abstained"]
            else ", ".join(champ["sources"])
        )
        champ_detail = (
            f"KG Triples: {'; '.join(champ['kg_triples'])}\n{champ['context'][:220]}"
            if not champ["abstained"]
            else "Early-exit gate saved 100% context tokens."
        )
        table.add_row(
            "Pareto Champion GraphRAG",
            str(champ["context_tokens"]),
            champ_status,
            champ_detail,
        )
        gt_srcs = ", ".join(case["ground_truth_sources"])
        console.print(
            Panel(
                f"[bold]Query:[/bold] {case['query']}\n"
                f"[bold]Expected:[/bold] {case['expected_answer']}\n"
                f"[bold]GT Sources:[/bold] {gt_srcs}",
                title=qt,
            )
        )
        console.print(table)


@app.command()
def query(
    question: str = typer.Argument(..., help="Natural language question to query"),
    k: int = typer.Option(6, help="Number of evidence facts to select"),
) -> None:
    settings = Settings()
    nlp = _load_spacy(settings.spacy_model)
    facts: list[dict] = json.loads((settings.data_dir / "facts.json").read_text(encoding="utf-8"))
    fact_map = {f["fact_id"]: f for f in facts}
    _raw_kg, dedup_kg, _comm, _stats = load_kg_artifacts(settings.kg_dir)

    with (settings.kg_dir / "null_gate.pkl").open("rb") as f:
        gate = pickle.load(f)

    embedder = BGEEmbedder(settings.embedding_model, device=settings.device, batch_size=1)
    q_vec = embedder.encode_queries([question])[0]
    q_ent_vec = embedder.encode_texts([question])[0]
    embedder.unload()

    with QdrantStore(settings.qdrant_path, settings.qdrant_url) as qdrant:
        d_hits = qdrant.search_single("facts", q_vec, limit=24, with_payload=False)
        e_hits = qdrant.search_single("entities", q_ent_vec, limit=8, with_payload=False)

    bm25_facts = BM25Index([f["contextual_text"] for f in facts], [f["fact_id"] for f in facts])
    b_hits = bm25_facts.search(question, limit=24)

    g_ret = GraphPPRRetriever(dedup_kg, facts, nlp, alpha=0.50, num_iters=15, use_hub_idf=True)
    seed_f = [(fid, score) for fid, score, _ in d_hits[:6]]
    g_out = g_ret.retrieve(question, entity_hits=e_hits, seed_facts=seed_f, limit=24)

    dense_list = [(fid, score) for fid, score, _ in d_hits]
    merged = _rrf_merge([dense_list, g_out["fact_hits"], b_hits], weights=[0.42, 0.35, 0.23])[:20]
    fids = [fid for fid, _ in merged if fid in fact_map]

    reranker = CrossEncoderReranker(settings.reranker_model, device=settings.device, batch_size=16)
    scores = reranker.score_pairs([(question, fact_map[fid]["contextual_text"]) for fid in fids])
    reranker.unload()

    ranked = sorted(zip(fids, scores, strict=True), key=lambda x: x[1], reverse=True)
    feat = extract_gate_features(
        [s for _, s in ranked],
        [s for _, s, _ in d_hits],
        [s for _, s in g_out["fact_hits"]],
    )
    abstain, null_prob = gate.predict_abstain(feat)

    if abstain:
        console.print(
            Panel(
                f"Insufficient information. (p_null={null_prob:.3f}, context_tokens=0)",
                title="Early-Exit Null Gate Triggered",
            )
        )
        return

    cands = [fact_map[fid] for fid, _ in ranked]
    selected = select_diverse_multihop(
        cands, k=k, max_per_article=2, source_hints=g_out["matched_sources"]
    )
    ctx, tok = format_compressed_context(
        selected, kg_triples=g_out["triples"], include_triples=True
    )
    ents_preview = g_out["matched_entities"][:5]
    console.print(
        Panel(
            ctx,
            title=f"Pareto Champion Context | Tokens={tok} | "
            f"p_null={null_prob:.3f} | Entities={ents_preview}",
        )
    )
