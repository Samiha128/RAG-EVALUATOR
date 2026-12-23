from itertools import pairwise

import pytest

from ragscope.ingestion import ChunkConfig, Document, chunk_document, load_txt


def doc(text: str) -> Document:
    return Document(text=text, source="a.txt")


def test_empty_text_gives_no_chunks():
    assert chunk_document(doc("")) == []
    assert chunk_document(doc("   \n ")) == []


def test_short_text_is_single_chunk():
    chunks = chunk_document(doc("hello world"), ChunkConfig(size=100, overlap=10))
    assert [c.text for c in chunks] == ["hello world"]


def test_splits_on_paragraphs_first():
    text = "Cats sit on mats.\n\nDogs bark all night long."
    chunks = chunk_document(doc(text), ChunkConfig(size=30, overlap=0))
    assert [c.text for c in chunks] == ["Cats sit on mats.", "Dogs bark all night long."]


def test_falls_back_to_sentences_then_words():
    text = "First sentence here. Second sentence is a bit longer than the first one."
    chunks = chunk_document(doc(text), ChunkConfig(size=30, overlap=0))
    assert all(len(c.text) <= 30 for c in chunks)
    assert chunks[0].text.startswith("First sentence here.")


def test_text_without_separators_is_hard_cut():
    chunks = chunk_document(doc("x" * 250), ChunkConfig(size=100, overlap=0, separators=[]))
    assert [len(c.text) for c in chunks] == [100, 100, 50]


def test_chunks_respect_size():
    text = " ".join(f"w{i}" for i in range(300))
    cfg = ChunkConfig(size=100, overlap=20)
    chunks = chunk_document(doc(text), cfg)
    assert len(chunks) > 1
    assert all(len(c.text) <= cfg.size for c in chunks)


def test_overlap_is_shared_between_consecutive_chunks():
    text = " ".join(f"w{i}" for i in range(200))
    chunks = chunk_document(doc(text), ChunkConfig(size=100, overlap=30))
    assert all(a.end > b.start for a, b in pairwise(chunks))


def test_no_text_lost():
    text = "Para one is here.\n\n" + " ".join(f"word{i}" for i in range(300))
    chunks = chunk_document(doc(text), ChunkConfig(size=120, overlap=30))
    joined = " ".join(c.text for c in chunks)
    for i in range(300):
        assert f"word{i}" in joined
    assert "Para one is here." in joined


def test_offsets_point_to_original_text():
    text = "Alpha one.\n\nBeta two is here.\n\nGamma three."
    for c in chunk_document(doc(text), ChunkConfig(size=25, overlap=0)):
        assert text[c.start : c.end].strip() == c.text


def test_min_chunk_size_drops_tiny_chunks():
    text = "A long enough first paragraph.\n\nok"
    cfg = ChunkConfig(size=33, overlap=0, min_chunk_size=5)
    assert [c.text for c in chunk_document(doc(text), cfg)] == ["A long enough first paragraph."]


def test_ids_are_deterministic_and_unique():
    text = "x " * 400
    cfg = ChunkConfig(size=50, overlap=5)
    a, b = chunk_document(doc(text), cfg), chunk_document(doc(text), cfg)
    assert [c.id for c in a] == [c.id for c in b]
    assert len({c.id for c in a}) == len(a)


@pytest.mark.parametrize(
    "kw",
    [{"size": 0}, {"size": 10, "overlap": 10}, {"size": 10, "overlap": -1}, {"min_chunk_size": -1}],
)
def test_invalid_config_rejected(kw):
    with pytest.raises(ValueError):
        ChunkConfig(**kw)


def test_load_txt(tmp_path):
    f = tmp_path / "n.txt"
    f.write_text("salam", encoding="utf-8")
    d = load_txt(f)
    assert (d.text, d.source) == ("salam", "n.txt")


def test_load_rejects_other_formats(tmp_path):
    f = tmp_path / "n.pdf"
    f.write_bytes(b"%PDF")
    with pytest.raises(ValueError):
        load_txt(f)
