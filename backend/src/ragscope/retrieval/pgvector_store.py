import json
from collections import defaultdict

import psycopg

from ..ingestion import Chunk
from .base import ChunkGraph, Relation, RetrievedChunk

# `vector` has no fixed size because each index can use a different embedding model.
# There is no approximate (HNSW) index on purpose: exact search is fast enough for our
# sizes, and an evaluator should not mix search errors with the quality it measures.
_SCHEMA = """
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS rag_indexes (
    id text PRIMARY KEY,
    created_at timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS rag_chunks (
    index_id text NOT NULL REFERENCES rag_indexes (id) ON DELETE CASCADE,
    chunk_id text NOT NULL,
    position integer NOT NULL,
    source text NOT NULL,
    text text NOT NULL,
    start_offset integer NOT NULL,
    end_offset integer NOT NULL,
    embedding vector,
    PRIMARY KEY (index_id, chunk_id)
);
-- Sparse indexes have no vectors. Needed for tables created before sparse existed.
ALTER TABLE rag_chunks ALTER COLUMN embedding DROP NOT NULL;

-- The graph: which chunk mentions which entity, and which relations it states.
CREATE TABLE IF NOT EXISTS rag_mentions (
    index_id text NOT NULL,
    chunk_id text NOT NULL,
    entity text NOT NULL,
    PRIMARY KEY (index_id, chunk_id, entity),
    FOREIGN KEY (index_id, chunk_id) REFERENCES rag_chunks ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS rag_relations (
    index_id text NOT NULL,
    chunk_id text NOT NULL,
    source text NOT NULL,
    relation text NOT NULL,
    target text NOT NULL,
    FOREIGN KEY (index_id, chunk_id) REFERENCES rag_chunks ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS rag_relations_chunk ON rag_relations (index_id, chunk_id);
"""


def _to_chunk(row: tuple) -> Chunk:
    return Chunk(id=row[0], text=row[1], source=row[2], index=row[3], start=row[4], end=row[5])


class PgVectorStore:
    def __init__(self, database_url: str):
        self._url = database_url

    def _connect(self) -> psycopg.Connection:
        # One short connection per operation: Neon closes idle ones when it sleeps.
        # `with` commits on success and rolls back on error.
        return psycopg.connect(self._url)

    def create_tables(self) -> None:
        with self._connect() as conn:
            conn.execute(_SCHEMA)

    def has_index(self, index_id: str) -> bool:
        with self._connect() as conn:
            row = conn.execute("SELECT 1 FROM rag_indexes WHERE id = %s", (index_id,)).fetchone()
        return row is not None

    def save_index(
        self,
        index_id: str,
        chunks: list[Chunk],
        vectors: list[list[float]] | None,
        graphs: list[ChunkGraph] | None = None,
    ) -> None:
        """All or nothing: a failure never leaves a half-built index behind."""
        embeddings = [None] * len(chunks) if vectors is None else [json.dumps(v) for v in vectors]
        rows = [
            (index_id, c.id, c.index, c.source, c.text, c.start, c.end, e)
            for c, e in zip(chunks, embeddings, strict=True)
        ]
        by_chunk = list(zip(chunks, graphs, strict=True)) if graphs else []
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                "INSERT INTO rag_indexes (id) VALUES (%s) ON CONFLICT DO NOTHING", (index_id,)
            )
            if cur.rowcount == 0:
                return  # another run saved the same index first
            cur.executemany(
                "INSERT INTO rag_chunks (index_id, chunk_id, position, source, text,"
                " start_offset, end_offset, embedding)"
                " VALUES (%s, %s, %s, %s, %s, %s, %s, %s::vector)",
                rows,
            )
            cur.executemany(
                "INSERT INTO rag_mentions (index_id, chunk_id, entity) VALUES (%s, %s, %s)"
                " ON CONFLICT DO NOTHING",
                [(index_id, c.id, entity) for c, g in by_chunk for entity in g.entities],
            )
            cur.executemany(
                "INSERT INTO rag_relations (index_id, chunk_id, source, relation, target)"
                " VALUES (%s, %s, %s, %s, %s)",
                [
                    (index_id, c.id, r.source, r.relation, r.target)
                    for c, g in by_chunk
                    for r in g.relations
                ],
            )

    def search(self, index_id: str, vector: list[float], top_k: int) -> list[RetrievedChunk]:
        # <=> is the cosine distance. chunk_id makes the order stable when scores are equal.
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT chunk_id, text, source, position, start_offset, end_offset,"
                " embedding <=> %s::vector AS distance"
                " FROM rag_chunks WHERE index_id = %s ORDER BY distance, chunk_id LIMIT %s",
                (json.dumps(vector), index_id, top_k),
            ).fetchall()
        return [RetrievedChunk(chunk=_to_chunk(r), score=1 - r[6]) for r in rows]

    def load_chunks(self, index_id: str) -> list[Chunk]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT chunk_id, text, source, position, start_offset, end_offset"
                " FROM rag_chunks WHERE index_id = %s ORDER BY source, position",
                (index_id,),
            ).fetchall()
        return [_to_chunk(r) for r in rows]

    def load_graphs(self, index_id: str) -> dict[str, ChunkGraph]:
        with self._connect() as conn:
            mentions = conn.execute(
                "SELECT chunk_id, entity FROM rag_mentions WHERE index_id = %s", (index_id,)
            ).fetchall()
            relations = conn.execute(
                "SELECT chunk_id, source, relation, target FROM rag_relations WHERE index_id = %s",
                (index_id,),
            ).fetchall()
        graphs: defaultdict[str, ChunkGraph] = defaultdict(ChunkGraph)
        for chunk_id, entity in mentions:
            graphs[chunk_id].entities.append(entity)
        for chunk_id, source, relation, target in relations:
            graphs[chunk_id].relations.append(
                Relation(source=source, relation=relation, target=target)
            )
        return dict(graphs)

    def delete_index(self, index_id: str) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM rag_indexes WHERE id = %s", (index_id,))
