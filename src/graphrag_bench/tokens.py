import tiktoken

_ENCODING = tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    if not text:
        return 0
    return len(_ENCODING.encode(text, disallowed_special=()))


def count_tokens_batch(texts: list[str]) -> list[int]:
    if not texts:
        return []
    encoded = _ENCODING.encode_batch(texts, disallowed_special=())
    return [len(ids) for ids in encoded]


def encode_tokens(text: str) -> list[int]:
    if not text:
        return []
    return _ENCODING.encode(text, disallowed_special=())


def decode_tokens(token_ids: list[int]) -> str:
    if not token_ids:
        return ""
    return _ENCODING.decode(token_ids)


def truncate_to_tokens(text: str, max_tokens: int) -> str:
    if max_tokens <= 0 or not text:
        return ""
    ids = encode_tokens(text)
    if len(ids) <= max_tokens:
        return text
    return decode_tokens(ids[:max_tokens])
