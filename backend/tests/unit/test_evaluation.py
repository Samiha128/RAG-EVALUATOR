import json

import pytest

from ragscope.config import RunConfig
from ragscope.evaluation import (
    CaseResult,
    EvalReport,
    EvidenceError,
    IndexStats,
    Judge,
    MetricResult,
    evaluate,
    find_evidence,
)
from ragscope.evaluation.context_metrics import context_precision, context_recall
from ragscope.generation import Completion, RagAnswer, RagPipeline
from ragscope.ingestion import Chunk, Document
from ragscope.provider_api import ProviderError
from ragscope.retrieval import MemoryStore, RetrievedChunk
from ragscope.testset import EvalCase, EvalSet

DOC = Document(text="Aaaa bbbb. Cccc dddd. Eeee ffff.", source="a.txt")


def case(*truth, category="direct"):
    return EvalCase(
        id="q1",
        question="q?",
        expected_answer="x",
        ground_truth_context=list(truth),
        category=category,
    )


def got(start, end, source="a.txt"):
    chunk = Chunk(
        id=f"{start}", text=DOC.text[start:end], source=source, index=0, start=start, end=end
    )
    return RetrievedChunk(chunk=chunk, score=1)


def recall(truth, *contexts):
    return context_recall(find_evidence(case(*truth), [DOC]), list(contexts)).score


def precision(truth, *contexts):
    return context_precision(find_evidence(case(*truth), [DOC]), list(contexts)).score


def test_recall():
    assert recall(["Aaaa bbbb."], got(0, 10)) == 1
    assert recall(["Aaaa bbbb."], got(11, 21)) == 0
    assert recall(["Aaaa bbbb."], got(0, 10, source="other.txt")) == 0
    assert recall(["Aaaa bbbb.", "Cccc dddd."], got(0, 10)) == 0.5


def test_recall_of_a_sentence_cut_in_two_chunks():
    assert recall(["Aaaa bbbb."], got(0, 5)) == 0.5
    assert recall(["Aaaa bbbb."], got(0, 6), got(4, 12)) == 1  # overlap is not counted twice


def test_precision_rewards_useful_chunks_ranked_first():
    good, bad = got(0, 10), got(11, 21)
    assert precision(["Aaaa bbbb."], good, bad) == 1
    assert precision(["Aaaa bbbb."], bad, good) == 0.5
    assert precision(["Aaaa bbbb."], bad) == 0
    assert precision(["Aaaa bbbb."]) == 0


def test_no_ground_truth_means_not_applicable():
    assert recall([], got(0, 10)) is None
    assert precision([], got(0, 10)) is None


def test_ground_truth_missing_from_documents_is_an_error():
    with pytest.raises(EvidenceError, match="q1"):
        find_evidence(case("Not there."), [DOC])


class FakeModel:
    def __init__(self, *replies):
        self.replies = list(replies)
        self.prompts = []

    def complete(self, system, user):
        self.prompts.append(user)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        text = reply if isinstance(reply, str) else json.dumps(reply)
        return Completion(text=text, input_tokens=10, output_tokens=2)


ANSWER = RagAnswer(
    question="q?",
    answer="the answer",
    contexts=[got(0, 10)],
    retrieval_seconds=0,
    generation_seconds=0,
    input_tokens=0,
    output_tokens=0,
)


def test_faithfulness_is_the_share_of_supported_claims():
    claims = [{"claim": "one", "supported": True}, {"claim": "two", "supported": False}]
    model = FakeModel({"claims": claims})
    result = Judge(model).faithfulness(case(), ANSWER)
    assert result.score == 0.5
    assert result.reason == "not supported: two"
    assert "Aaaa bbbb." in model.prompts[0] and "the answer" in model.prompts[0]


def test_faithfulness_without_claims_is_not_applicable():
    result = Judge(FakeModel({"claims": []})).faithfulness(case(), ANSWER)
    assert (result.score, result.error) == (None, None)


@pytest.mark.parametrize("verdict,score", [("yes", 1), ("partial", 0.5), ("no", 0)])
def test_verdicts(verdict, score):
    reply = {"reason": "r", "verdict": verdict}
    assert Judge(FakeModel(reply)).correctness(case(), ANSWER).score == score
    assert Judge(FakeModel(reply)).answer_relevancy(case(), ANSWER).score == score


def test_relevancy_is_not_asked_for_unanswerable_questions():
    model = FakeModel()
    assert Judge(model).answer_relevancy(case(category="unanswerable"), ANSWER).score is None
    assert model.prompts == []


def test_reply_wrapped_in_text_is_accepted():
    reply = 'Sure!\n```json\n{"reason": "r", "verdict": "yes"}\n```'
    assert Judge(FakeModel(reply)).correctness(case(), ANSWER).score == 1


def test_bad_reply_is_asked_again_and_tokens_are_counted():
    good = {"reason": "r", "verdict": "yes"}
    result = Judge(FakeModel("hmm", good)).correctness(case(), ANSWER)
    assert (result.score, result.input_tokens) == (1, 20)


@pytest.mark.parametrize(
    "replies",
    [["hmm", '{"verdict": "maybe", "reason": ""}'], ["{", "[]"], [ProviderError("down")]],
)
def test_judge_failure_is_an_error_not_a_zero(replies):
    result = Judge(FakeModel(*replies)).correctness(case(), ANSWER)
    assert result.score is None and result.error


INDEX = IndexStats(id="i", chunks=1, reused=False, seconds=1, embedding_tokens=1000)


class FakeRetriever:
    def retrieve(self, query, top_k):
        return [got(0, 10)]


def test_one_failed_question_does_not_stop_the_run():
    cases = [case("Aaaa bbbb.").model_copy(update={"id": i}) for i in ("ok", "broken")]
    generator = FakeModel("fine", ProviderError("down"))
    judge = Judge(FakeModel({"reason": "r", "verdict": "yes"}))
    results = evaluate(
        RagPipeline(FakeRetriever(), generator, "s", 1),
        judge,
        ["context_recall", "correctness"],
        EvalSet(name="t", test_cases=cases),
        [DOC],
    )
    config = RunConfig(
        generation={"model": "g"},
        judge={"model": "j", "metrics": ["context_recall", "correctness", "faithfulness"]},
    )
    report = EvalReport(config=config, test_set="t", index=INDEX, results=results)
    assert report.failed_cases == 1
    assert report.summary["correctness"].model_dump() == {"average": 1, "scored": 1, "errors": 0}
    assert report.summary["faithfulness"].average is None
    assert json.loads(report.model_dump_json())["summary"]["context_recall"]["average"] == 1


def report(seconds, prices, tokens=100, index=INDEX):
    """One answer per item of `seconds`, 100 tokens in and 10 out for each."""
    results = [
        CaseResult(
            case=case(),
            answer=ANSWER.model_copy(
                update={
                    "retrieval_seconds": s,
                    "generation_seconds": 1.0,
                    "input_tokens": tokens,
                    "output_tokens": 10,
                }
            ),
            metrics=[MetricResult(name="correctness", score=1, input_tokens=50, output_tokens=5)],
        )
        for s in seconds
    ]
    config = RunConfig(generation={"model": "g"}, judge={"model": "j"}, prices=prices)
    return EvalReport(
        config=config, test_set="t", index=index, query_embedding_tokens=40, results=results
    )


PRICES = {
    "g": {"input": 1, "output": 10},
    "j": {"input": 2, "output": 4},
    "text-embedding-3-small": {"input": 5},
}


def test_latency():
    p = report([0.1] * 19 + [9.0], PRICES).performance
    assert p.retrieval_seconds.p95 == 0.1  # one slow question out of 20 is ignored
    assert p.total_seconds.average == pytest.approx(1 + (19 * 0.1 + 9) / 20)
    assert report([0.1, 9.0], PRICES).performance.retrieval_seconds.p95 == 9.0


def test_costs_separate_the_rag_from_the_judge():
    p = report([1, 1], PRICES).performance
    # 2 questions: 200 in * $1 + 20 out * $10 + 40 embedded * $5, per million
    assert p.cost_per_question == pytest.approx((200 + 200 + 200) / 2 / 1e6)
    assert p.index_cost == pytest.approx(1000 * 5 / 1e6)
    assert p.judge_cost == pytest.approx((100 * 2 + 10 * 4) / 1e6)


def test_reused_index_costs_nothing():
    index = INDEX.model_copy(update={"reused": True, "embedding_tokens": 0})
    assert report([1], PRICES, index=index).performance.index_cost == 0


def test_graph_extraction_is_part_of_the_index_cost():
    index = INDEX.model_copy(
        update={"extraction_input_tokens": 100, "extraction_output_tokens": 10}
    )
    dense = report([1], PRICES, index=index)
    config = RunConfig(
        generation={"model": "g"},
        judge={"model": "j"},
        extraction={"model": "g"},
        retrieval={"mode": "graph"},
        prices=PRICES,
    )
    graph = dense.model_copy(update={"config": config}).performance
    # 1000 embedded * $5 + 100 in * $1 + 10 out * $10, per million
    assert graph.index_cost == pytest.approx((5000 + 100 + 100) / 1e6)
    unknown = config.model_copy(
        update={"extraction": config.extraction.model_copy(update={"model": "?"})}
    )
    assert dense.model_copy(update={"config": unknown}).performance.index_cost is None


def test_unknown_cost_is_not_shown_as_free():
    assert report([1], {}).performance.cost_per_question is None
    assert report([1], PRICES, tokens=0).performance.cost_per_question is None


def test_no_answer_means_no_performance():
    failed = report([], PRICES)
    failed.results = [CaseResult(case=case(), error="down")]
    assert failed.performance is None


def test_memory_store_ranks_by_similarity():
    store = MemoryStore()
    chunks = [got(0, 10).chunk, got(11, 21).chunk]
    store.save_index("i", chunks, [[0.0, 1.0], [2.0, 0.1]])
    assert [r.chunk for r in store.search("i", [1.0, 0.0], 1)] == [chunks[1]]
