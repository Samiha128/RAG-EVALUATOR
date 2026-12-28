import pytest

from ragscope.config import RunConfig
from ragscope.ingestion import Chunk
from ragscope.retrieval import (
    HybridRetriever,
    RetrievedChunk,
    SparseRetriever,
    create_retriever,
)
from ragscope.text import tokenize


def chunk(id, text=""):
    return Chunk(id=id, text=text, source="a.txt", index=0, start=0, end=len(text))


def ids(found):
    return [r.chunk.id for r in found]


def test_tokenize_ignores_case_and_accents():
    assert tokenize("Les Congés, ERR-42!") == ["les", "conges", "err", "42"]
    # The same letter can be stored as one character or as a letter plus an accent.
    assert tokenize("cafe\u0301") == tokenize("caf\u00e9") == ["cafe"]


def test_sparse_finds_exact_words_only():
    r = SparseRetriever([chunk("a", "error ERR42 on login"), chunk("b", "how to log out")])
    assert ids(r.retrieve("what is err42", 5)) == ["a"]
    assert r.retrieve("banana", 5) == []


def test_sparse_rare_word_beats_common_word():
    r = SparseRetriever(
        [chunk("a", "office rules"), chunk("b", "office hours"), chunk("c", "holiday rules office")]
    )
    assert ids(r.retrieve("office holiday", 1)) == ["c"]


def test_sparse_prefers_the_shorter_chunk():
    r = SparseRetriever([chunk("long", "holiday " + "word " * 50), chunk("short", "holiday list")])
    assert ids(r.retrieve("holiday", 2)) == ["short", "long"]


def test_sparse_matches_the_bm25_formula():
    # 2 chunks of 2 words, "x" once in one of them: idf * 1 * 2.5 / 2.5 = ln(2)
    r = SparseRetriever([chunk("a", "x y"), chunk("b", "z w")])
    assert r.retrieve("x", 1)[0].score == pytest.approx(0.693147, abs=1e-6)


def test_sparse_without_chunks():
    assert SparseRetriever([]).retrieve("x", 3) == []


class Ranked:
    """Returns a fixed ranking."""

    def __init__(self, *names):
        self.names = names

    def retrieve(self, query, top_k):
        return [RetrievedChunk(chunk=chunk(n), score=0) for n in self.names[:top_k]]


def test_hybrid_prefers_what_both_searches_found():
    r = HybridRetriever(Ranked("a", "both"), Ranked("b", "both"))
    found = r.retrieve("q", 3)
    assert ids(found) == ["both", "a", "b"]
    assert found[0].score == pytest.approx(2 * 0.5 / 62)


def test_hybrid_looks_further_than_top_k():
    r = HybridRetriever(Ranked("a", "x", "both"), Ranked("b", "y", "both"))
    assert ids(r.retrieve("q", 1)) == ["both"]


@pytest.mark.parametrize(
    "weight,expected",
    [(1.0, ["a", "b"]), (0.0, ["c", "d"]), (0.9, ["a", "b", "c", "d"])],
)
def test_hybrid_weight(weight, expected):
    r = HybridRetriever(Ranked("a", "b"), Ranked("c", "d"), dense_weight=weight)
    assert ids(r.retrieve("q", 4)) == expected


@pytest.mark.parametrize("mode", ["dense", "hybrid"])
def test_factory_rejects_missing_embedder(mode):
    config = RunConfig(generation={"model": "g"}, judge={"model": "j"}, retrieval={"mode": mode})
    with pytest.raises(ValueError, match="embedder"):
        create_retriever(config, None, None, "i")
