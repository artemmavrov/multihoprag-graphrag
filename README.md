# GraphRAG Pareto Benchmark on MultiHopRAG

Production-grade, zero-LLM-indexing-cost **GraphRAG** and hybrid retrieval benchmark on [`yixuantt/MultiHopRAG`](https://huggingface.co/datasets/yixuantt/MultiHopRAG) (609 news articles, 2,556 queries across `inference_query`, `comparison_query`, `temporal_query`, and `null_query`).

Built with **uv**, **Qdrant**, **MLflow**, **NetworkX + SciPy Sparse Personalized PageRank**, **spaCy**, **BAAI/bge-base-en-v1.5**, and **BAAI/bge-reranker-base** tuned for a 4 GB VRAM GPU (RTX 3050 Laptop).

## Key Highlights

- **Pareto Dominance**: `15_pareto_champion_k6_nullgate` improves `Doc Recall@6` from **0.5665** (Vanilla Vector RAG 512-token chunks) to **0.7450** (+31.5% relative) and `MRR@6` from **0.7015** to **0.8911** while cutting average context consumption from **2,824.6** to **341.1 tokens/query** (**-87.9%**).
- **Zero-LLM Knowledge Graph Construction**: Extracts **19,773** canonical entities, **2,953** SVO triples, **72,264** co-occurrence edges, and **320** Louvain communities across **47,005** sentence-level facts with **0 LLM indexing tokens**.
- **3-Stage Entity Deduplication & Compression**: Lexical normalization, contextual person/acronym resolution, and BGE semantic merging (`cosine >= 0.90`) shrink unique entities by **9.36%**, plus article-grouped context formatting eliminates repeated document headers.
- **Calibrated Early-Exit Null Gate**: 5-fold out-of-fold logistic gate achieves **92.03%** null-query rejection (`F1 = 0.9187`, only **1.11%** false rejection on answerable queries), emitting `0` context tokens when evidence is absent.

## Project Structure

```text
multihoprag-graphrag/
├── src/graphrag_bench/
│   ├── config.py
│   ├── tokens.py
│   ├── data_loader.py
│   ├── chunking.py
│   ├── kg_builder.py
│   ├── embeddings.py
│   ├── vector_store.py
│   ├── bm25_index.py
│   ├── graph_retriever.py
│   ├── reranker.py
│   ├── null_gate.py
│   ├── metrics.py
│   ├── experiments.py
│   ├── visualization.py
│   └── cli.py
├── tests/
├── artifacts/
├── docker-compose.yml
├── pyproject.toml
├── REPORT.md
└── README.md
```

## Quickstart (`uv`)

```bash
uv sync
uv run graphrag download
uv run graphrag index
uv run graphrag inspect-kg
uv run graphrag evaluate
uv run graphrag demo
```

### Interactive Live Query

```bash
uv run graphrag query "Did TechCrunch and The Verge both report on Sam Bankman-Fried's criminal trial?"
```

### Optional Docker Services (Qdrant Server + MLflow UI)

```bash
docker compose up -d
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

## Testing & Linting

```bash
uv run pytest
uv run ruff check src tests
```
