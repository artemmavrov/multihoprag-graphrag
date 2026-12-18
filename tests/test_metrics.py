from graphrag_bench.metrics import compute_pareto_frontier, evaluate_predictions


def test_evaluate_predictions_metrics_and_null_gate() -> None:
    queries = [
        {
            "query_id": 0,
            "query": "What happened?",
            "answer": "Alpha",
            "question_type": "inference_query",
            "evidence_list": [
                {"url": "https://a.com/1", "fact": "Company X acquired Startup Y in 2023."},
                {"url": "https://b.com/2", "fact": "Startup Y makes widgets."},
            ],
        },
        {
            "query_id": 1,
            "query": "Unknown query?",
            "answer": "Insufficient information.",
            "question_type": "null_query",
            "evidence_list": [],
        },
    ]
    predictions = [
        {
            "items": [
                {"url": "https://a.com/1", "text": "Company X acquired Startup Y in 2023."},
                {"url": "https://c.com/3", "text": "Unrelated sentence."},
                {"url": "https://b.com/2", "text": "Startup Y makes widgets globally."},
            ],
            "context_tokens": 120,
            "abstained": False,
            "latency_ms": 10.0,
        },
        {
            "items": [],
            "context_tokens": 0,
            "abstained": True,
            "latency_ms": 5.0,
        },
    ]

    res = evaluate_predictions(queries, predictions, k=3)
    assert res["doc_recall"] == 1.0
    assert res["fact_recall"] == 1.0
    assert res["hit"] == 1.0
    assert res["all_evidence_hit"] == 1.0
    assert res["mrr"] == 1.0
    assert res["null_rejection_rate"] == 1.0
    assert res["false_rejection_rate"] == 0.0
    assert res["null_gate_f1"] == 1.0
    assert res["avg_context_tokens"] == 60.0


def test_compute_pareto_frontier() -> None:
    rows = [
        {"name": "a", "avg_context_tokens": 100, "doc_recall": 0.60},
        {"name": "b", "avg_context_tokens": 200, "doc_recall": 0.55},
        {"name": "c", "avg_context_tokens": 250, "doc_recall": 0.85},
        {"name": "d", "avg_context_tokens": 900, "doc_recall": 0.80},
        {"name": "e", "avg_context_tokens": 1200, "doc_recall": 0.90},
    ]
    frontier = compute_pareto_frontier(rows, x_key="avg_context_tokens", y_key="doc_recall")
    assert [r["name"] for r in frontier] == ["a", "c", "e"]
