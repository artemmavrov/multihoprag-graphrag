from graphrag_bench.kg_builder import _is_acronym_of, lexical_normalize_entity
from graphrag_bench.reranker import format_compressed_context, select_diverse_multihop


def test_lexical_normalization_and_acronyms() -> None:
    assert lexical_normalize_entity("The Federal Reserve") == "federal reserve"
    assert lexical_normalize_entity("Apple Inc.") == "apple"
    assert lexical_normalize_entity("Sam Bankman-Fried's") == "sam bankman-fried"
    assert _is_acronym_of("SBF", "Sam Bankman-Fried")
    assert _is_acronym_of("FTC", "Federal Trade Commission")
    assert not _is_acronym_of("ABC", "Federal Trade Commission")


def test_diversity_selection_and_grouped_compression() -> None:
    cands = [
        {
            "article_id": 1,
            "title": "Art 1",
            "source": "TechCrunch",
            "published_date": "2023-10-01",
            "text": "Fact 1a.",
        },
        {
            "article_id": 1,
            "title": "Art 1",
            "source": "TechCrunch",
            "published_date": "2023-10-01",
            "text": "Fact 1b.",
        },
        {
            "article_id": 1,
            "title": "Art 1",
            "source": "TechCrunch",
            "published_date": "2023-10-01",
            "text": "Fact 1c.",
        },
        {
            "article_id": 2,
            "title": "Art 2",
            "source": "The Verge",
            "published_date": "2023-10-02",
            "text": "Fact 2a.",
        },
    ]
    selected = select_diverse_multihop(cands, k=3, max_per_article=2, source_hints=["The Verge"])
    assert len(selected) == 3
    assert {s["article_id"] for s in selected} == {1, 2}

    ctx, tok = format_compressed_context(
        selected, kg_triples=["(SBF, founded, FTX)"], include_triples=True
    )
    assert ctx.count("[Art 1 | TechCrunch | 2023-10-01]") == 1
    assert "KG Relations: (SBF, founded, FTX)" in ctx
    assert tok > 0
