import math

from ..ingestion import Chunk
from .base import ChunkGraph, RetrievedChunk


def _cosine(a: list[float], b: list[float]) -> float:
    norm = math.hypot(*a) * math.hypot(*b)
    return sum(x * y for x, y in zip(a, b, strict=True)) / norm if norm else 0.0


class MemoryStore:
    """Same behavior as PgVectorStore without a database. Lost when the program ends."""

    def __init__(self):
        self._indexes: dict[str, tuple[list[Chunk], list[list[float]] | None]] = {}
        self._graphs: dict[str, dict[str, ChunkGraph]] = {}

    def has_index(self, index_id: str) -> bool:
        return index_id in self._indexes

    def save_index(
        self,
        index_id: str,
        chunks: list[Chunk],
        vectors: list[list[float]] | None,
        graphs: list[ChunkGraph] | None = None,
    ) -> None:
        if vectors is not None and len(vectors) != len(chunks):
            raise ValueError("every chunk needs one vector")
        by_chunk = {c.id: g for c, g in zip(chunks, graphs, strict=True)} if graphs else {}
        self._graphs.setdefault(index_id, by_chunk)
        self._indexes.setdefault(index_id, (chunks, vectors))

    def load_chunks(self, index_id: str) -> list[Chunk]:
        return self._indexes[index_id][0]

    def load_graphs(self, index_id: str) -> dict[str, ChunkGraph]:
        return self._graphs[index_id]

    def search(self, index_id: str, vector: list[float], top_k: int) -> list[RetrievedChunk]:
        chunks, vectors = self._indexes[index_id]
        found = [
            RetrievedChunk(chunk=c, score=_cosine(vector, v))
            for c, v in zip(chunks, vectors or [], strict=True)
        ]
        return sorted(found, key=lambda r: (-r.score, r.chunk.id))[:top_k]
