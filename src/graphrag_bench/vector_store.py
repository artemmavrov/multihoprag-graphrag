from pathlib import Path

import numpy as np
import torch
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, QueryRequest, VectorParams


class QdrantStore:
    def __init__(self, qdrant_path: Path, qdrant_url: str | None = None) -> None:
        self.qdrant_url = qdrant_url
        if qdrant_url:
            self.client = QdrantClient(url=qdrant_url)
        else:
            qdrant_path.mkdir(parents=True, exist_ok=True)
            self.client = QdrantClient(path=str(qdrant_path))

    def recreate_collection(self, name: str, dim: int = 768) -> None:
        if self.client.collection_exists(name):
            self.client.delete_collection(name)
        self.client.create_collection(
            collection_name=name,
            vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
        )

    def upsert_vectors(
        self,
        collection: str,
        ids: list[int],
        vectors: np.ndarray,
        payloads: list[dict],
        batch_size: int = 256,
    ) -> None:
        total = len(ids)
        for start in range(0, total, batch_size):
            end = min(start + batch_size, total)
            points = [
                PointStruct(
                    id=int(ids[i]),
                    vector=vectors[i].tolist(),
                    payload=payloads[i],
                )
                for i in range(start, end)
            ]
            self.client.upsert(collection_name=collection, points=points, wait=True)

    def search_single(
        self,
        collection: str,
        vector: np.ndarray,
        limit: int = 10,
        with_payload: bool = True,
    ) -> list[tuple[int, float, dict]]:
        response = self.client.query_points(
            collection_name=collection,
            query=vector.tolist(),
            limit=limit,
            with_payload=with_payload,
        )
        return [(int(pt.id), float(pt.score), pt.payload or {}) for pt in response.points]

    def search_batch(
        self,
        collection: str,
        vectors: np.ndarray,
        limit: int = 10,
        batch_size: int = 64,
        with_payload: bool = False,
    ) -> list[list[tuple[int, float, dict]]]:
        results: list[list[tuple[int, float, dict]]] = []
        total = len(vectors)
        for start in range(0, total, batch_size):
            end = min(start + batch_size, total)
            requests = [
                QueryRequest(
                    query=vectors[i].tolist(),
                    limit=limit,
                    with_payload=with_payload,
                )
                for i in range(start, end)
            ]
            responses = self.client.query_batch_points(
                collection_name=collection,
                requests=requests,
            )
            for resp in responses:
                results.append(
                    [(int(pt.id), float(pt.score), pt.payload or {}) for pt in resp.points]
                )
        return results

    def search_batch_fast(
        self,
        collection: str,
        query_vecs: np.ndarray,
        doc_ids: list[int],
        doc_vecs: np.ndarray,
        limit: int = 10,
        batch_size: int = 256,
    ) -> list[list[tuple[int, float, dict]]]:
        if self.qdrant_url:
            return self.search_batch(
                collection, query_vecs, limit=limit, batch_size=64, with_payload=False
            )
        if len(doc_vecs) == 0 or len(query_vecs) == 0:
            return [[] for _ in range(len(query_vecs))]

        device = "cuda" if torch.cuda.is_available() else "cpu"
        d_tensor = torch.from_numpy(doc_vecs).to(device=device, dtype=torch.float32)
        k = min(limit, len(doc_ids))
        results: list[list[tuple[int, float, dict]]] = []

        with torch.no_grad():
            for start in range(0, len(query_vecs), batch_size):
                end = min(start + batch_size, len(query_vecs))
                q_tensor = torch.from_numpy(query_vecs[start:end]).to(
                    device=device, dtype=torch.float32
                )
                sims = q_tensor @ d_tensor.T
                top_vals, top_idx = torch.topk(sims, k=k, dim=1)
                vals_np = top_vals.cpu().numpy()
                idx_np = top_idx.cpu().numpy()
                for row_vals, row_idx in zip(vals_np, idx_np, strict=True):
                    results.append(
                        [
                            (int(doc_ids[int(di)]), float(sc), {})
                            for di, sc in zip(row_idx, row_vals, strict=True)
                        ]
                    )

        del d_tensor
        if device == "cuda":
            torch.cuda.empty_cache()

        for probe_idx in (0, len(query_vecs) // 2):
            qdrant_probe = self.search_single(
                collection, query_vecs[probe_idx], limit=min(5, k), with_payload=False
            )
            q_ids = {pid for pid, _s, _p in qdrant_probe}
            f_ids = {pid for pid, _s, _p in results[probe_idx][: min(5, k)]}
            if q_ids and len(q_ids & f_ids) < min(4, len(q_ids)):
                raise RuntimeError(
                    f"Qdrant parity mismatch on collection {collection}: {q_ids} vs {f_ids}"
                )
        return results

    def collection_count(self, name: str) -> int:
        if not self.client.collection_exists(name):
            return 0
        return int(self.client.count(collection_name=name).count)

    def close(self) -> None:
        self.client.close()

    def __enter__(self) -> "QdrantStore":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
