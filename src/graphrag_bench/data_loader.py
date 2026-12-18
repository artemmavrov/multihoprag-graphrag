import json
import re
from datetime import datetime
from pathlib import Path

from datasets import load_dataset

from graphrag_bench.config import Settings, ensure_dirs

_MOJIBAKE_MAP = {
    "\u00e2\u20ac\u2122": "'",
    "\u00e2\u20ac\u02dc": "'",
    "\u00e2\u20ac\u0153": '"',
    "\u00e2\u20ac\u009d": '"',
    "\u00e2\u20ac\u201d": "-",
    "\u00e2\u20ac\u201c": "-",
    "\u00e2\u20ac\u00a6": "...",
    "\u00c2\u00a0": " ",
    "\u00c2": " ",
    "\u2019": "'",
    "\u2018": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u2014": "-",
    "\u2013": "-",
    "\u00a0": " ",
}


def fix_mojibake(text: str) -> str:
    if not text:
        return ""
    result = text
    for bad, good in _MOJIBAKE_MAP.items():
        if bad in result:
            result = result.replace(bad, good)
    return re.sub(r"\s+", " ", result).strip()


def normalize_text_for_match(text: str) -> str:
    cleaned = fix_mojibake(text).lower()
    cleaned = re.sub(r"[^a-z0-9\s]", " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def normalize_date(raw_date: str) -> str:
    if not raw_date:
        return ""
    raw = str(raw_date).strip()
    if len(raw) >= 10 and re.match(r"^\d{4}-\d{2}-\d{2}", raw):
        return raw[:10]
    for fmt in ("%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S", "%B %d, %Y", "%b %d, %Y"):
        try:
            return datetime.strptime(raw, fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue
    return raw[:10]


def download_dataset(settings: Settings) -> tuple[list[dict], list[dict]]:
    ensure_dirs(settings)
    corpus_ds = load_dataset("yixuantt/MultiHopRAG", "corpus", split="train")
    queries_ds = load_dataset("yixuantt/MultiHopRAG", "MultiHopRAG", split="train")

    corpus: list[dict] = []
    for idx, row in enumerate(corpus_ds):
        corpus.append(
            {
                "article_id": idx,
                "title": fix_mojibake(str(row.get("title") or "")),
                "author": fix_mojibake(str(row.get("author") or "")),
                "url": str(row.get("url") or "").strip(),
                "source": fix_mojibake(str(row.get("source") or "")),
                "category": fix_mojibake(str(row.get("category") or "")),
                "published_at": str(row.get("published_at") or "").strip(),
                "published_date": normalize_date(str(row.get("published_at") or "")),
                "body": str(row.get("body") or "").strip(),
            }
        )

    queries: list[dict] = []
    for idx, row in enumerate(queries_ds):
        ev_list = []
        for ev in row.get("evidence_list") or []:
            ev_list.append(
                {
                    "title": fix_mojibake(str(ev.get("title") or "")),
                    "author": fix_mojibake(str(ev.get("author") or "")),
                    "url": str(ev.get("url") or "").strip(),
                    "source": fix_mojibake(str(ev.get("source") or "")),
                    "category": fix_mojibake(str(ev.get("category") or "")),
                    "published_at": str(ev.get("published_at") or "").strip(),
                    "published_date": normalize_date(str(ev.get("published_at") or "")),
                    "fact": fix_mojibake(str(ev.get("fact") or "")),
                }
            )
        queries.append(
            {
                "query_id": idx,
                "query": fix_mojibake(str(row.get("query") or "")),
                "answer": fix_mojibake(str(row.get("answer") or "")),
                "question_type": str(row.get("question_type") or "").strip(),
                "evidence_list": ev_list,
            }
        )

    if len(corpus) != 609:
        raise ValueError(f"Expected 609 corpus articles, got {len(corpus)}")
    if len(queries) != 2556:
        raise ValueError(f"Expected 2556 queries, got {len(queries)}")

    _write_json(settings.raw_dir / "corpus.json", corpus)
    _write_json(settings.raw_dir / "queries.json", queries)
    return corpus, queries


def _write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def load_corpus(settings: Settings) -> list[dict]:
    path = settings.raw_dir / "corpus.json"
    if not path.exists():
        raise FileNotFoundError(f"Corpus file not found: {path}. Run `graphrag download` first.")
    return json.loads(path.read_text(encoding="utf-8"))


def load_queries(settings: Settings) -> list[dict]:
    path = settings.raw_dir / "queries.json"
    if not path.exists():
        raise FileNotFoundError(f"Queries file not found: {path}. Run `graphrag download` first.")
    return json.loads(path.read_text(encoding="utf-8"))
