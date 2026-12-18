import re

import numpy as np
from rank_bm25 import BM25Okapi

from graphrag_bench.data_loader import fix_mojibake

_TOKEN_PATTERN = re.compile(r"[a-z0-9]+(?:[-'][a-z0-9]+)*")


def tokenize_bm25(text: str) -> list[str]:
    if not text:
        return []
    return _TOKEN_PATTERN.findall(fix_mojibake(text).lower())


class BM25Index:
    def __init__(self, texts: list[str], item_ids: list[int]) -> None:
        self.item_ids = list(item_ids)
        tokenized = [tokenize_bm25(t) for t in texts]
        self.bm25 = BM25Okapi(tokenized)

    def search(self, query: str, limit: int = 20) -> list[tuple[int, float]]:
        tokens = tokenize_bm25(query)
        if not tokens:
            return []
        scores = np.asarray(self.bm25.get_scores(tokens), dtype=np.float32)
        n = len(scores)
        if n == 0:
            return []
        k = min(limit, n)
        top_idx = np.argpartition(scores, -k)[-k:]
        top_idx = top_idx[np.argsort(scores[top_idx])[::-1]]
        return [(self.item_ids[int(i)], float(scores[i])) for i in top_idx if scores[i] > 0.0]

    def search_batch(self, queries: list[str], limit: int = 20) -> list[list[tuple[int, float]]]:
        return [self.search(q, limit=limit) for q in queries]
