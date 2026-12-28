import pytest
from pydantic import ValidationError

from ragscope.config import RunConfig


def cfg(**over):
    base = {
        "generation": {"model": "gpt-6-luna"},
        "judge": {"model": "gpt-6.1-terra"},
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
        prices={"other-model": {"input": 1}},
    )
    assert a.index_fingerprint() == b.index_fingerprint()


def test_rate_limit_does_not_change_the_index():
    limited = cfg(embedding={"requests_per_minute": 5})
    assert limited.index_fingerprint() == cfg().index_fingerprint()


def test_build_time_changes_rebuild_the_index():
    base = cfg().index_fingerprint()
    assert cfg(chunking={"size": 800}).index_fingerprint() != base
    assert cfg(embedding={"model": "text-embedding-3-large"}).index_fingerprint() != base


def test_dense_and_hybrid_share_an_index_but_not_sparse():
    dense = cfg().index_fingerprint()
    assert cfg(retrieval={"mode": "hybrid"}).index_fingerprint() == dense
    assert cfg(retrieval={"mode": "sparse"}).index_fingerprint() != dense


MOCK = {"provider": "mock", "model": "mock"}


def graph(**over):
    return cfg(**{"retrieval": {"mode": "graph"}, "extraction": {"model": "e"}, **over})


def test_graph_needs_an_extraction_model_and_the_others_refuse_it():
    assert graph().embedding is not None  # the entry chunks come from dense search
    with pytest.raises(ValidationError, match="needs an extraction model"):
        graph(extraction=None)
    with pytest.raises(ValidationError, match="only used when"):
        graph(retrieval={"mode": "dense"})


def test_graph_cannot_start_from_more_chunks_than_it_returns():
    with pytest.raises(ValidationError, match="entry_k"):
        graph(retrieval={"mode": "graph", "top_k": 2, "entry_k": 3})


def test_only_the_extraction_model_changes_the_graph():
    base = graph().index_fingerprint()
    other_search = {"mode": "graph", "hops": 2, "entry_k": 1}
    assert graph(retrieval=other_search).index_fingerprint() == base
    limited = {"model": "e", "requests_per_minute": 5}
    assert graph(extraction=limited).index_fingerprint() == base
    longer = {"model": "e", "max_output_tokens": 9000}
    assert graph(extraction=longer).index_fingerprint() == base
    assert graph(extraction={"model": "e", "reasoning_effort": "low"}).index_fingerprint() != base
    assert graph(extraction={"model": "other"}).index_fingerprint() != base
    assert cfg().index_fingerprint() != base


def test_dense_indexes_made_before_the_graph_existed_keep_their_id():
    assert set(cfg().build_config()) == {"chunking", "embedding"}


def test_mock_extraction_is_a_mock_run():
    assert graph(extraction=MOCK).uses_mock


def test_snapshot_roundtrip_and_no_secrets():
    c = cfg(retrieval={"mode": "hybrid"})
    snap = c.snapshot()
    assert RunConfig.model_validate_json(snap) == c
    assert "api_key" not in snap
