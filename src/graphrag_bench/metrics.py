import numpy as np

from graphrag_bench.data_loader import normalize_text_for_match


def _fact_matches(
    gt_fact_norm: str, gt_tokens: set[str], doc_norms: list[str], doc_token_sets: list[set[str]]
) -> bool:
    if not gt_fact_norm:
        return False
    for d_norm, d_tokens in zip(doc_norms, doc_token_sets, strict=True):
        if gt_fact_norm in d_norm:
            return True
        if len(d_norm) >= 25 and d_norm in gt_fact_norm:
            return True
        if gt_tokens and len(gt_tokens & d_tokens) / len(gt_tokens) >= 0.70:
            return True
    return False


def evaluate_predictions(
    queries: list[dict],
    predictions: list[dict],
    k: int,
) -> dict:
    if len(queries) != len(predictions):
        raise ValueError(
            f"Mismatched lengths: {len(queries)} queries vs {len(predictions)} predictions"
        )

    non_null_records: list[dict] = []
    null_abstained = 0
    null_total = 0
    non_null_abstained = 0
    all_tokens: list[int] = []
    all_latencies: list[float] = []

    for q, pred in zip(queries, predictions, strict=True):
        q_type = q["question_type"]
        abstained = bool(pred.get("abstained", False))
        ctx_tokens = int(pred.get("context_tokens", 0))
        latency_ms = float(pred.get("latency_ms", 0.0))
        all_tokens.append(ctx_tokens)
        all_latencies.append(latency_ms)

        if q_type == "null_query":
            null_total += 1
            if abstained:
                null_abstained += 1
            continue

        if abstained:
            non_null_abstained += 1

        gt_urls = list(dict.fromkeys(ev["url"] for ev in q["evidence_list"] if ev.get("url")))
        gt_url_set = set(gt_urls)
        gt_facts = [
            normalize_text_for_match(ev["fact"]) for ev in q["evidence_list"] if ev.get("fact")
        ]
        gt_fact_tokens = [set(f.split()) for f in gt_facts]

        items = [] if abstained else pred.get("items", [])[:k]
        retrieved_urls = [it.get("url", "") for it in items]
        retrieved_url_set = set(retrieved_urls)

        if gt_url_set and not abstained:
            doc_recall = len(retrieved_url_set & gt_url_set) / len(gt_url_set)
            hit = 1.0 if (retrieved_url_set & gt_url_set) else 0.0
            all_evidence_hit = 1.0 if gt_url_set.issubset(retrieved_url_set) else 0.0
            mrr = 0.0
            seen_urls: set[str] = set()
            hits = 0
            prec_sum = 0.0
            for rank_idx, url in enumerate(retrieved_urls, start=1):
                if url in gt_url_set:
                    if mrr == 0.0:
                        mrr = 1.0 / rank_idx
                    if url not in seen_urls:
                        seen_urls.add(url)
                        hits += 1
                        prec_sum += hits / rank_idx
            ap = prec_sum / len(gt_url_set)
        else:
            doc_recall = 0.0
            hit = 0.0
            all_evidence_hit = 0.0
            mrr = 0.0
            ap = 0.0

        if gt_facts and not abstained:
            doc_norms = [normalize_text_for_match(it.get("text", "")) for it in items]
            doc_token_sets = [set(dn.split()) for dn in doc_norms]
            matched_facts = sum(
                1
                for gf, gft in zip(gt_facts, gt_fact_tokens, strict=True)
                if _fact_matches(gf, gft, doc_norms, doc_token_sets)
            )
            fact_recall = matched_facts / len(gt_facts)
        else:
            fact_recall = 0.0

        non_null_records.append(
            {
                "question_type": q_type,
                "doc_recall": doc_recall,
                "fact_recall": fact_recall,
                "mrr": mrr,
                "map": ap,
                "hit": hit,
                "all_evidence_hit": all_evidence_hit,
                "tokens": ctx_tokens,
            }
        )

    def _agg(records: list[dict]) -> dict:
        if not records:
            return {
                "count": 0,
                "doc_recall": 0.0,
                "fact_recall": 0.0,
                "mrr": 0.0,
                "map": 0.0,
                "hit": 0.0,
                "all_evidence_hit": 0.0,
            }
        return {
            "count": len(records),
            "doc_recall": float(np.mean([r["doc_recall"] for r in records])),
            "fact_recall": float(np.mean([r["fact_recall"] for r in records])),
            "mrr": float(np.mean([r["mrr"] for r in records])),
            "map": float(np.mean([r["map"] for r in records])),
            "hit": float(np.mean([r["hit"] for r in records])),
            "all_evidence_hit": float(np.mean([r["all_evidence_hit"] for r in records])),
        }

    overall = _agg(non_null_records)
    by_type = {}
    for qt in ("inference_query", "comparison_query", "temporal_query"):
        by_type[qt] = _agg([r for r in non_null_records if r["question_type"] == qt])

    non_null_total = len(non_null_records)
    tp = null_abstained
    fp = non_null_abstained
    fn = null_total - null_abstained
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    tokens_arr = np.asarray(all_tokens, dtype=np.float64)
    lat_arr = np.asarray(all_latencies, dtype=np.float64)

    return {
        "k": k,
        "total_queries": len(queries),
        "non_null_queries": non_null_total,
        "null_queries": null_total,
        "doc_recall": overall["doc_recall"],
        "fact_recall": overall["fact_recall"],
        "mrr": overall["mrr"],
        "map": overall["map"],
        "hit": overall["hit"],
        "all_evidence_hit": overall["all_evidence_hit"],
        "null_rejection_rate": (null_abstained / null_total) if null_total > 0 else 0.0,
        "false_rejection_rate": (non_null_abstained / non_null_total)
        if non_null_total > 0
        else 0.0,
        "null_gate_precision": precision,
        "null_gate_f1": f1,
        "avg_context_tokens": float(np.mean(tokens_arr)),
        "median_context_tokens": float(np.median(tokens_arr)),
        "p95_context_tokens": float(np.percentile(tokens_arr, 95)),
        "avg_latency_ms": float(np.mean(lat_arr)),
        "by_question_type": by_type,
    }


def compute_pareto_frontier(
    results: list[dict],
    x_key: str = "avg_context_tokens",
    y_key: str = "doc_recall",
) -> list[dict]:
    sorted_pts = sorted(results, key=lambda r: (r[x_key], -r[y_key]))
    frontier: list[dict] = []
    best_y = -1.0
    for pt in sorted_pts:
        if pt[y_key] > best_y + 1e-9:
            frontier.append(pt)
            best_y = pt[y_key]
    return frontier
