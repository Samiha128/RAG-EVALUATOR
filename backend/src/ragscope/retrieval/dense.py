from ..embeddings import EmbeddingProvider
from .base import RetrievedChunk, VectorStore


class DenseRetriever:
    """Search by meaning. `embedder` must be the one that built the index."""

    def __init__(self, store: VectorStore, embedder: EmbeddingProvider, index_id: str):
        self._store = store
        self._embedder = embedder
        self._index_id = index_id

    def retrieve(self, query: str, top_k: int) -> list[RetrievedChunk]:
        return self._store.search(self._index_id, self._embedder.embed_query(query), top_k)
