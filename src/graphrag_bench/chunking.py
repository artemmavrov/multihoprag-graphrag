import re

from graphrag_bench.data_loader import fix_mojibake
from graphrag_bench.tokens import count_tokens, decode_tokens, encode_tokens

_BOILERPLATE_PREFIXES = (
    "loading",
    "tweet of the day",
    "quote of the day",
    "read more",
    "subscribe",
    "sign up for",
)


def build_chunks_512(corpus: list[dict], chunk_size: int = 512, overlap: int = 64) -> list[dict]:
    chunks: list[dict] = []
    stride = max(1, chunk_size - overlap)
    chunk_id = 0
    for article in corpus:
        body = article.get("body", "")
        token_ids = encode_tokens(body)
        if not token_ids:
            continue
        for start in range(0, len(token_ids), stride):
            window = token_ids[start : start + chunk_size]
            text = decode_tokens(window).strip()
            if not text:
                continue
            chunks.append(
                {
                    "chunk_id": chunk_id,
                    "article_id": article["article_id"],
                    "url": article["url"],
                    "title": article["title"],
                    "source": article["source"],
                    "published_date": article["published_date"],
                    "author": article["author"],
                    "category": article["category"],
                    "text": text,
                    "token_count": len(window),
                }
            )
            chunk_id += 1
            if start + chunk_size >= len(token_ids):
                break
    return chunks


def build_chunks_256_meta(
    corpus: list[dict], chunk_size: int = 256, overlap: int = 32
) -> list[dict]:
    chunks: list[dict] = []
    stride = max(1, chunk_size - overlap)
    chunk_id = 0
    for article in corpus:
        body = article.get("body", "")
        header = (
            f"[Title: {article['title']} | "
            f"Source: {article['source']} | "
            f"Date: {article['published_date']}]"
        )
        token_ids = encode_tokens(body)
        if not token_ids:
            continue
        for start in range(0, len(token_ids), stride):
            window = token_ids[start : start + chunk_size]
            body_text = decode_tokens(window).strip()
            if not body_text:
                continue
            full_text = f"{header}\n{body_text}"
            chunks.append(
                {
                    "chunk_id": chunk_id,
                    "article_id": article["article_id"],
                    "url": article["url"],
                    "title": article["title"],
                    "source": article["source"],
                    "published_date": article["published_date"],
                    "author": article["author"],
                    "category": article["category"],
                    "text": full_text,
                    "raw_text": body_text,
                    "token_count": count_tokens(full_text),
                }
            )
            chunk_id += 1
            if start + chunk_size >= len(token_ids):
                break
    return chunks


def _is_boilerplate(sent: str) -> bool:
    low = sent.strip().lower()
    if len(low) < 12:
        return True
    return any(low == p or low.startswith(p + " ") for p in _BOILERPLATE_PREFIXES)


def _split_long_sentence(text: str, max_tokens: int = 110) -> list[str]:
    if count_tokens(text) <= max_tokens:
        return [text]
    parts = re.split(r"(?<=[;:])\s+", text)
    if len(parts) == 1:
        parts = re.split(r"\s+-\s+", text)
    out: list[str] = []
    buf = ""
    for part in parts:
        candidate = f"{buf} {part}".strip() if buf else part
        if count_tokens(candidate) <= max_tokens:
            buf = candidate
        else:
            if buf:
                out.append(buf)
            buf = part
    if buf:
        out.append(buf)
    return out


def build_facts(corpus: list[dict], nlp) -> list[dict]:
    facts: list[dict] = []
    fact_id = 0
    texts = [fix_mojibake(article.get("body", "")) for article in corpus]
    docs = nlp.pipe(texts, batch_size=32, disable=["ner"])
    for article, doc in zip(corpus, docs, strict=True):
        raw_sents = [s.text.strip() for s in doc.sents if s.text.strip()]
        merged_sents: list[str] = []
        for sent in raw_sents:
            if _is_boilerplate(sent) and len(sent) < 35:
                continue
            if len(sent) < 35 and merged_sents:
                merged_sents[-1] = f"{merged_sents[-1]} {sent}".strip()
            else:
                merged_sents.append(sent)

        final_sents: list[str] = []
        for sent in merged_sents:
            if len(sent) < 35 and len(final_sents) > 0:
                final_sents[-1] = f"{final_sents[-1]} {sent}".strip()
            elif len(sent) >= 25:
                final_sents.extend(_split_long_sentence(sent, max_tokens=110))

        for sent in final_sents:
            contextual_text = (
                f"[{article['source']} | {article['published_date']} | {article['title']}] {sent}"
            )
            facts.append(
                {
                    "fact_id": fact_id,
                    "article_id": article["article_id"],
                    "url": article["url"],
                    "title": article["title"],
                    "source": article["source"],
                    "published_date": article["published_date"],
                    "author": article["author"],
                    "category": article["category"],
                    "text": sent,
                    "contextual_text": contextual_text,
                    "raw_token_count": count_tokens(sent),
                    "token_count": count_tokens(contextual_text),
                }
            )
            fact_id += 1
    return facts
