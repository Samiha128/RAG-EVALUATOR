"""Needs a real Postgres with pgvector: set DATABASE_URL, otherwise skipped.

Safe on a database in use: each test only touches the index ids it creates.
"""

import os
import uuid

import psycopg
import pytest

from ragscope.config import RunConfig
from ragscope.embeddings import FakeEmbedder
from ragscope.extraction import MockExtractor
from ragscope.ingestion import Chunk, Document
from ragscope.retrieval import ChunkGraph, PgVectorStore, Relation, build_index, create_retriever

URL = os.environ.get("DATABASE_URL")
pytestmark = pytest.mark.skipif(not URL, reason="DATABASE_URL is not set")


@pytest.fixture
def store():
    s = PgVectorStore(URL)
    s.create_tables()
    return s


@pytest.fixture
def new_id(store):
    ids = []

    def make():
        ids.append(f"test-{uuid.uuid4().hex}")
        return ids[-1]

    yield make
    for i in ids:
        store.delete_index(i)


def chunk(name):
    return Chunk(id=name, text=f"text {name}", source="a.txt", index=0, start=3, end=9)


def test_closest_chunks_come_first(store, new_id):
    index = new_id()
    chunks = [chunk("far"), chunk("near"), chunk("exact")]
    store.save_index(index, chunks, [[0.0, 1.0], [1.0, 1.0], [2.0, 0.0]])
    found = store.search(index, [1.0, 0.0], top_k=2)
    assert [r.chunk for r in found] == [chunk("exact"), chunk("near")]
    assert [r.score for r in found] == pytest.approx([1.0, 0.7071], abs=1e-4)


def test_indexes_are_isolated_even_with_different_vector_sizes(store, new_id):
    a, b = new_id(), new_id()
    store.save_index(a, [chunk("a")], [[1.0, 0.0]])
    store.save_index(b, [chunk("b")], [[1.0, 0.0, 0.0]])
    assert [r.chunk.id for r in store.search(a, [1.0, 0.0], 10)] == ["a"]
    assert [r.chunk.id for r in store.search(b, [1.0, 0.0, 0.0], 10)] == ["b"]


def test_failed_save_leaves_nothing_behind(store, new_id):
    index = new_id()
    with pytest.raises(psycopg.errors.UniqueViolation):
        store.save_index(index, [chunk("x"), chunk("x")], [[1.0], [1.0]])
    assert not store.has_index(index)


def test_saving_twice_keeps_the_first(store, new_id):
    index = new_id()
    store.save_index(index, [chunk("a")], [[1.0]])
    store.save_index(index, [chunk("b")], [[1.0]])
    assert [r.chunk.id for r in store.search(index, [1.0], 10)] == ["a"]


def test_graph_comes_back_as_saved(store, new_id):
    index = new_id()
    graph = ChunkGraph(
        entities=["HR portal", "VPN"],
        relations=[Relation(source="HR portal", relation="needs", target="VPN")],
    )
    store.save_index(index, [chunk("a"), chunk("b")], [[1.0], [1.0]], [graph, ChunkGraph()])
    loaded = store.load_graphs(index)
    assert list(loaded) == ["a"]
    assert sorted(loaded["a"].entities) == graph.entities
    assert loaded["a"].relations == graph.relations
    store.delete_index(index)
    assert store.load_graphs(index) == {}


@pytest.mark.parametrize("mode", ["dense", "sparse", "hybrid", "graph"])
def test_documents_to_retrieved_chunk(store, mode):
    marker = uuid.uuid4().hex  # makes the index id unique to this test
    docs = [
        Document(text="Employees get 22 days of holiday.", source="holiday.txt"),
        Document(text=f"The office opens at nine. {marker}", source="office.txt"),
    ]
    config = RunConfig(
        generation={"model": "g"},
        judge={"model": "j"},
        retrieval={"mode": mode, "top_k": 1, **({"entry_k": 1} if mode == "graph" else {})},
        extraction={"provider": "mock", "model": "mock"} if mode == "graph" else None,
    )
    embedder = None if mode == "sparse" else FakeEmbedder()
    index = build_index(docs, config, embedder, store, MockExtractor())
    try:
        retriever = create_retriever(config, store, embedder, index)
        found = retriever.retrieve("how many days of holiday", 1)
        assert [r.chunk.source for r in found] == ["holiday.txt"]
    finally:
        store.delete_index(index)
