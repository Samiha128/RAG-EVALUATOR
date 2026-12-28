from ragscope.evaluation.mock_judge import MockJudge
from ragscope.generation import MockChat, RagAnswer, build_prompt
from ragscope.generation.mock import NO_ANSWER
from ragscope.ingestion import Chunk
from ragscope.retrieval import RetrievedChunk
from ragscope.testset import EvalCase

TEXT = "The office opens at nine. Every employee gets 22 days of paid leave."
CONTEXTS = [
    RetrievedChunk(
        chunk=Chunk(id="1", text=TEXT, source="a.txt", index=0, start=0, end=len(TEXT)), score=1
    )
]
CASE = EvalCase(id="q", question="How many days of paid leave?", expected_answer="22 days")


def answer(text):
    return RagAnswer(
        question=CASE.question,
        answer=text,
        contexts=CONTEXTS,
        retrieval_seconds=0,
        generation_seconds=0,
        input_tokens=0,
        output_tokens=0,
    )


def test_chat_copies_the_closest_sentence():
    text = MockChat().complete("", build_prompt(CASE.question, CONTEXTS)).text
    assert text == "Every employee gets 22 days of paid leave."


def test_chat_refuses_when_nothing_matches():
    for contexts in (CONTEXTS, []):
        prompt = build_prompt("How much is the end-of-year bonus?", contexts)
        assert MockChat().complete("", prompt).text == NO_ANSWER


def scores(text, case=CASE):
    judge = MockJudge()
    metrics = (judge.faithfulness, judge.answer_relevancy, judge.correctness)
    return [m(case, answer(text)).score for m in metrics]


def test_judge_good_answer():
    assert scores("Every employee gets 22 days of paid leave.") == [1, 1, 1]


def test_judge_wrong_answers():
    assert scores("The office opens at nine.") == [1, 0, 0]  # true, but another subject
    assert scores("Holidays last 40 weeks.") == [0, 0, 0]  # invented


def test_judge_refusal():
    assert scores(NO_ANSWER) == [None, 0, 0]
    case = CASE.model_copy(update={"category": "unanswerable", "expected_answer": NO_ANSWER})
    assert scores(NO_ANSWER, case) == [None, None, 1]
