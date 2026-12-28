from pathlib import Path

import pytest
from pydantic import ValidationError

from ragscope.ingestion import ChunkConfig, chunk_document, load_txt
from ragscope.testset import EvalSet, load_test_set

DEMO = Path(__file__).parents[3] / "data" / "demo"


def test_demo_ground_truth_is_really_in_the_documents():
    texts = [load_txt(p).text for p in (DEMO / "documents").glob("*.txt")]
    cases = load_test_set(DEMO / "test_set.json").test_cases
    assert len(texts) == 3 and len(cases) == 10
    for case in cases:
        for sentence in case.ground_truth_context:
            assert any(sentence in t for t in texts), (case.id, sentence)
        assert bool(case.ground_truth_context) == (case.category != "unanswerable")


def test_demo_is_big_enough_to_make_retrieval_choose():
    docs = [load_txt(p) for p in (DEMO / "documents").glob("*.txt")]
    assert sum(len(chunk_document(d, ChunkConfig())) for d in docs) >= 10


@pytest.mark.parametrize(
    "cases",
    [
        [],
        [{"id": "a", "question": "q", "expected_answer": "x"}] * 2,
        [{"id": "a", "question": "", "expected_answer": "x"}],
        [{"id": "a", "question": "q"}],
    ],
)
def test_invalid_test_sets_are_rejected(cases):
    with pytest.raises(ValidationError):
        EvalSet(name="t", test_cases=cases)
