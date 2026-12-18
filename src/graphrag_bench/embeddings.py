import gc
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

_BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class BGEEmbedder:
    def __init__(self, model_name: str, device: str = "cuda", batch_size: int = 64) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self.device = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
        model_kwargs = {"torch_dtype": torch.float16} if self.device == "cuda" else {}
        self.model: SentenceTransformer | None = SentenceTransformer(
            model_name,
            device=self.device,
            model_kwargs=model_kwargs,
        )

    def encode_texts(self, texts: list[str], cache_path: Path | None = None) -> np.ndarray:
        if cache_path is not None and cache_path.exists():
            return np.load(cache_path)
        if self.model is None:
            raise RuntimeError("Embedder has been unloaded from memory.")
        if not texts:
            return np.empty((0, 768), dtype=np.float32)
        embeddings = self.model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        ).astype(np.float32)
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(cache_path, embeddings)
        return embeddings

    def encode_passages(self, passages: list[str], cache_path: Path | None = None) -> np.ndarray:
        return self.encode_texts(passages, cache_path=cache_path)

    def encode_queries(self, queries: list[str], cache_path: Path | None = None) -> np.ndarray:
        if cache_path is not None and cache_path.exists():
            return np.load(cache_path)
        prefixed = [f"{_BGE_QUERY_PREFIX}{q}" for q in queries]
        return self.encode_texts(prefixed, cache_path=cache_path)

    def unload(self) -> None:
        if self.model is not None:
            del self.model
            self.model = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
