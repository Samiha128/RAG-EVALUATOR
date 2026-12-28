from ..config import RunConfig
from ..embeddings import EmbeddingProvider
from .base import Retriever, VectorStore
from .dense import DenseRetriever
from .graph import GraphRetriever
from .hybrid import HybridRetriever
from .memory_store import MemoryStore
from .pgvector_store import PgVectorStore
from .sparse import SparseRetriever


def create_retriever(
    config: RunConfig, store: VectorStore, embedder: EmbeddingProvider | None, index_id: str
) -> Retriever:
    """The retriever for the mode the user chose. Sparse needs no embedder."""
    settings = config.retrieval
    if settings.mode == "sparse":
        return SparseRetriever(store.load_chunks(index_id))
    if embedder is None:
        raise ValueError(f"retrieval mode {settings.mode!r} needs an embedder")
    dense = DenseRetriever(store, embedder, index_id)
    if settings.mode == "dense":
        return dense
    if settings.mode == "graph":
        return GraphRetriever(
            dense,
            store.load_chunks(index_id),
            store.load_graphs(index_id),
            settings.entry_k,
            settings.hops,
        )
    return HybridRetriever(
        dense, SparseRetriever(store.load_chunks(index_id)), settings.dense_weight
    )


def open_store(database_url: str | None) -> VectorStore:
    """Without a database, indexes live in memory and are rebuilt every run."""
    if not database_url:
        return MemoryStore()
    store = PgVectorStore(database_url)
    store.create_tables()
    return store
