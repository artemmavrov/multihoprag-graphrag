import gc
from collections import defaultdict

import torch
from sentence_transformers import CrossEncoder

from graphrag_bench.tokens import count_tokens


class CrossEncoderReranker:
    def __init__(
        self,
        model_name: str,
        device: str = "cuda",
        batch_size: int = 32,
        max_length: int = 256,
    ) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self.device = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
        model_kwargs = {"torch_dtype": torch.float16} if self.device == "cuda" else {}
        self.model: CrossEncoder | None = CrossEncoder(
            model_name,
            device=self.device,
            max_length=max_length,
            model_kwargs=model_kwargs,
        )

    def score_pairs(self, pairs: list[tuple[str, str]]) -> list[float]:
        if self.model is None:
            raise RuntimeError("Reranker has been unloaded from memory.")
        if not pairs:
            return []
        scores = self.model.predict(
            pairs,
            batch_size=self.batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return [float(s) for s in scores]

    def unload(self) -> None:
        if self.model is not None:
            del self.model
            self.model = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def select_diverse_multihop(
    candidates: list[dict],
    k: int,
    max_per_article: int = 2,
    source_hints: list[str] | None = None,
) -> list[dict]:
    if not candidates or k <= 0:
        return []
    hint_set = {s.lower() for s in (source_hints or [])}
    selected: list[dict] = []
    article_counts: dict[int, int] = defaultdict(int)
    used_indices: set[int] = set()

    for pass_limit in (1, max_per_article):
        if len(selected) >= k:
            break
        for idx, cand in enumerate(candidates):
            if idx in used_indices:
                continue
            aid = cand["article_id"]
            if article_counts[aid] < pass_limit:
                selected.append(cand)
                used_indices.add(idx)
                article_counts[aid] += 1
                if len(selected) >= k:
                    break

    if len(selected) < k:
        for idx, cand in enumerate(candidates):
            if idx not in used_indices:
                selected.append(cand)
                used_indices.add(idx)
                if len(selected) >= k:
                    break

    if hint_set and len(selected) > 1:
        selected_sources = {it.get("source", "").lower() for it in selected}
        missing_hints = hint_set - selected_sources
        if missing_hints:
            for cand in candidates:
                src_low = cand.get("source", "").lower()
                if src_low in missing_hints and cand not in selected:
                    selected[-1] = cand
                    missing_hints.discard(src_low)
                    if not missing_hints:
                        break
    return selected[:k]


def format_compressed_context(
    selected_items: list[dict],
    kg_triples: list[str] | None = None,
    include_triples: bool = True,
) -> tuple[str, int]:
    if not selected_items:
        return "", 0
    grouped: dict[int, list[dict]] = {}
    order: list[int] = []
    for item in selected_items:
        aid = item["article_id"]
        if aid not in grouped:
            grouped[aid] = []
            order.append(aid)
        grouped[aid].append(item)

    blocks: list[str] = []
    seen_texts: set[str] = set()
    for aid in order:
        group = grouped[aid]
        first = group[0]
        header = f"[{first['title']} | {first['source']} | {first['published_date']}]"
        snippets: list[str] = []
        for item in group:
            txt = item.get("raw_text") or item.get("text") or ""
            norm = txt.strip()
            if norm and norm not in seen_texts:
                seen_texts.add(norm)
                snippets.append(norm)
        if snippets:
            blocks.append(f"{header}\n" + " ".join(snippets))

    if include_triples and kg_triples:
        blocks.append("KG Relations: " + "; ".join(kg_triples[:3]))

    formatted = "\n\n".join(blocks)
    return formatted, count_tokens(formatted)


def format_raw_context(selected_items: list[dict]) -> tuple[str, int]:
    if not selected_items:
        return "", 0
    blocks = []
    for item in selected_items:
        txt = item.get("contextual_text") or item.get("text") or ""
        blocks.append(txt)
    formatted = "\n\n".join(blocks)
    return formatted, count_tokens(formatted)
