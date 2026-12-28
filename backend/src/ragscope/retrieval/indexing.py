import hashlib
import json
from collections.abc import Callable
from typing import Protocol

from ..config import RunConfig
from ..embeddings import EmbeddingProvider
from ..ingestion import Document, chunk_document
from .base import ChunkGraph, VectorStore


class GraphExtractor(Protocol):
    def extract(self, text: str) -> ChunkGraph: ...


def compute_index_id(documents: list[Document], config: RunConfig) -> str:
    """Same documents + same build config => same id, so the index can be reused."""
    content = sorted((d.source, d.text) for d in documents)
    blob = json.dumps([config.index_fingerprint(), content])
    return hashlib.sha256(blob.encode()).hexdigest()[:32]


def build_index(
    documents: list[Document],
    config: RunConfig,
    embedder: EmbeddingProvider | None,
    store: VectorStore,
    extractor: GraphExtractor | None = None,
    on_progress: Callable[[str], None] = lambda _: None,
) -> str:
    """Chunk, embed (except for sparse), extract the graph (only for graph) and store the
    documents. Returns the index id."""
    if config.extraction and extractor is None:
        raise ValueError("graph retrieval needs an extractor")
    if config.embedding and embedder is None:
        raise ValueError(f"retrieval mode {config.retrieval.mode!r} needs an embedder")
    sources = [d.source for d in documents]
    if len(set(sources)) != len(sources):
        raise ValueError("two documents have the same file name")

    index_id = compute_index_id(documents, config)
    if store.has_index(index_id):
        return index_id  # nothing changed: do not pay for the models again

    chunks = [c for d in documents for c in chunk_document(d, config.chunking)]
    if not chunks:
        raise ValueError("the documents contain no text to index")
    vectors = embedder.embed_documents([c.text for c in chunks]) if config.embedding else None
    graphs = None
    if config.extraction:
        graphs = []
        for i, chunk in enumerate(chunks, start=1):
            on_progress(f"extracting {i}/{len(chunks)}")
            graphs.append(extractor.extract(chunk.text))
    store.save_index(index_id, chunks, vectors, graphs)
    return index_id
