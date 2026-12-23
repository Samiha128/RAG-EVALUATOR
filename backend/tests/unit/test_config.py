import pytest
from pydantic import ValidationError

from ragscope.config import RunConfig


def cfg(**over):
    base = {
        "generation": {"model": "gpt-5-mini"},
        "judge": {"model": "gpt-5"},
    }
    base.update(over)
    return RunConfig(**base)


def test_defaults_are_valid_and_dense():
    c = cfg()
    assert c.retrieval.mode == "dense"
    assert c.embedding.model == "text-embedding-3-small"  # default filled explicitly
    assert c.chunking.size == 500


def test_discriminated_retrieval_hybrid_fields():
    c = cfg(retrieval={"mode": "hybrid", "dense_weight": 0.7})
    assert c.retrieval.fusion == "rrf"


def test_fusion_rejected_for_dense():
    with pytest.raises(ValidationError):
        cfg(retrieval={"mode": "dense", "fusion": "rrf"})


def test_unknown_mode_rejected():
    with pytest.raises(ValidationError):
        cfg(retrieval={"mode": "magic"})


def test_sparse_forbids_embedding():
    with pytest.raises(ValidationError):
        cfg(retrieval={"mode": "sparse"}, embedding={"model": "x"})


def test_sparse_without_embedding_ok():
    assert cfg(retrieval={"mode": "sparse"}).embedding is None


def test_api_key_is_rejected_so_secrets_never_reach_snapshots():
    with pytest.raises(ValidationError):
        cfg(generation={"model": "m", "api_key": "sk-secret"})


def test_bad_base_url_and_empty_model():
    with pytest.raises(ValidationError):
        cfg(generation={"model": "m", "base_url": "ftp://x"})
    with pytest.raises(ValidationError):
        cfg(generation={"model": " "})


def test_bad_values_rejected():
    with pytest.raises(ValidationError):
        cfg(retrieval={"mode": "dense", "top_k": 0})
    with pytest.raises(ValidationError):
        cfg(chunking={"size": 10, "overlap": 10})
    with pytest.raises(ValidationError):
        cfg(retrieval={"mode": "hybrid", "dense_weight": 1.5})
    with pytest.raises(ValidationError):
        cfg(judge={"model": "m", "metrics": []})


def test_query_time_changes_keep_the_same_index():
    a = cfg()
    b = cfg(
        retrieval={"mode": "dense", "top_k": 10},
        generation={"model": "other-model"},
        judge={"model": "other-judge"},
    )
    assert a.index_fingerprint() == b.index_fingerprint()


def test_build_time_changes_rebuild_the_index():
    base = cfg().index_fingerprint()
    assert cfg(chunking={"size": 800}).index_fingerprint() != base
    assert cfg(embedding={"model": "text-embedding-3-large"}).index_fingerprint() != base
    assert cfg(retrieval={"mode": "hybrid"}).index_fingerprint() != base


def test_snapshot_roundtrip_and_no_secrets():
    c = cfg(retrieval={"mode": "hybrid"})
    snap = c.snapshot()
    assert RunConfig.model_validate_json(snap) == c
    assert "api_key" not in snap
