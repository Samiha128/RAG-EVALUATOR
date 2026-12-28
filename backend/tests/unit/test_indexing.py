import pytest

from ragscope.config import RunConfig
from ragscope.embeddings import FakeEmbedder
from ragscope.ingestion import Document
from ragscope.retrieval import ChunkGraph, build_index
from ragscope.retrieval.memory_store import MemoryStore


class CountingEmbedder(FakeEmbedder):
    calls = 0

    def embed_documents(self, texts):
        self.calls += 1
        return super().embed_documents(texts)


def config(**over):
    return RunConfig(generation={"model": "g"}, judge={"model": "j"}, **over)


DOCS = [Document(text="Paris is in France.", source="a.txt")]


def test_same_documents_and_config_are_embedded_once():
    store, embedder = MemoryStore(), CountingEmbedder()
    first = build_index(DOCS, config(), embedder, store)
    second = build_index(DOCS, config(retrieval={"mode": "dense", "top_k": 9}), embedder, store)
    assert first == second
    assert embedder.calls == 1


def test_changed_document_or_chunking_gives_a_new_index():
    store, embedder = MemoryStore(), FakeEmbedder()
    edited = [Document(text="Paris is in France!", source="a.txt")]
    ids = {
        build_index(DOCS, config(), embedder, store),
        build_index(edited, config(), embedder, store),
        build_index(DOCS, config(chunking={"size": 300}), embedder, store),
    }
    assert len(ids) == 3


def test_sparse_index_needs_no_embedder():
    store = MemoryStore()
    index_id = build_index(DOCS, config(retrieval={"mode": "sparse"}), None, store)
    assert [c.text for c in store.load_chunks(index_id)] == ["Paris is in France."]


def test_dense_index_without_embedder_is_rejected():
    with pytest.raises(ValueError, match="embedder"):
        build_index(DOCS, config(), None, MemoryStore())


@pytest.mark.parametrize("docs", [[], [Document(text="  ", source="a.txt")], DOCS + DOCS])
def test_unusable_documents_are_rejected(docs):
    with pytest.raises(ValueError):
        build_index(docs, config(), FakeEmbedder(), MemoryStore())


class CountingExtractor:
    calls = 0

    def extract(self, text):
        self.calls += 1
        return ChunkGraph(entities=[text])


def test_graph_is_extracted_once_for_each_chunk():
    store, extractor, progress = MemoryStore(), CountingExtractor(), []
    graph = config(retrieval={"mode": "graph"}, extraction={"model": "e"})
    docs = [*DOCS, Document(text="Rabat is in Morocco.", source="b.txt")]
    for _ in range(2):
        index_id = build_index(docs, graph, FakeEmbedder(), store, extractor, progress.append)
    assert extractor.calls == 2
    assert progress == ["extracting 1/2", "extracting 2/2"]
    graphs = store.load_graphs(index_id)
    assert {c.id: [c.text] for c in store.load_chunks(index_id)} == {
        chunk_id: g.entities for chunk_id, g in graphs.items()
    }


def test_graph_index_without_extractor_is_rejected():
    graph = config(retrieval={"mode": "graph"}, extraction={"model": "e"})
    with pytest.raises(ValueError, match="extractor"):
        build_index(DOCS, graph, FakeEmbedder(), MemoryStore())
