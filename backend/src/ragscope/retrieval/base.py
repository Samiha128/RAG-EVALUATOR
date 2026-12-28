from typing import Protocol

from pydantic import BaseModel, Field

from ..ingestion import Chunk


class RetrievedChunk(BaseModel):
    chunk: Chunk
    score: float  # higher = better, only comparable within the same retrieval mode
    linked_by: str = ""  # graph only: the entity that led to this chunk


class Relation(BaseModel):
    source: str
    relation: str
    target: str


class ChunkGraph(BaseModel):
    """What one chunk says: the entities it mentions and how they are related."""

    entities: list[str] = Field(default_factory=list)
    relations: list[Relation] = Field(default_factory=list)


class Retriever(Protocol):
    """Same interface for every mode."""

    def retrieve(self, query: str, top_k: int) -> list[RetrievedChunk]:
        """Best chunks first."""
        ...


class VectorStore(Protocol):
    def has_index(self, index_id: str) -> bool: ...

    def save_index(
        self,
        index_id: str,
        chunks: list[Chunk],
        vectors: list[list[float]] | None,
        graphs: list[ChunkGraph] | None = None,
    ) -> None:
        """`vectors` is None for a sparse index, `graphs` for all but a graph index."""
        ...

    def load_chunks(self, index_id: str) -> list[Chunk]: ...

    def load_graphs(self, index_id: str) -> dict[str, ChunkGraph]:
        """By chunk id."""
        ...

    def search(self, index_id: str, vector: list[float], top_k: int) -> list[RetrievedChunk]: ...
