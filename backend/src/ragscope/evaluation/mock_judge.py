import re

from ..generation import RagAnswer
from ..generation.mock import NO_ANSWER
from ..testset import EvalCase
from ..text import key_words
from .results import MetricResult


def _share(wanted: set[str], found: set[str]) -> float:
    return len(wanted & found) / len(wanted) if wanted else 0.0


def _verdict(share: float) -> float:
    return 1.0 if share >= 0.6 else 0.5 if share >= 0.3 else 0.0


class MockJudge:
    """Same interface as Judge, but only counts shared words: it does not understand the
    text. Free and predictable, to check the program and not the quality of a RAG."""

    def faithfulness(self, case: EvalCase, answer: RagAnswer) -> MetricResult:
        if answer.answer == NO_ANSWER:
            return MetricResult(name="faithfulness", reason="the answer makes no factual claim")
        context = key_words(" ".join(c.chunk.text for c in answer.contexts))
        sentences = [s for s in re.split(r"(?<=[.!?])\s+", answer.answer) if key_words(s)]
        supported = sum(_share(key_words(s), context) >= 0.8 for s in sentences)
        return MetricResult(
            name="faithfulness",
            score=supported / len(sentences) if sentences else None,
            reason=f"{supported}/{len(sentences)} sentences found in the context",
        )

    def answer_relevancy(self, case: EvalCase, answer: RagAnswer) -> MetricResult:
        if case.category == "unanswerable":
            reason = "the question has no answer in the documents"
            return MetricResult(name="answer_relevancy", reason=reason)
        if answer.answer == NO_ANSWER:
            return MetricResult(name="answer_relevancy", score=0, reason="no answer given")
        share = _share(key_words(case.question), key_words(answer.answer))
        return MetricResult(
            name="answer_relevancy",
            score=_verdict(share),
            reason=f"{share:.0%} of the question's words are in the answer",
        )

    def correctness(self, case: EvalCase, answer: RagAnswer) -> MetricResult:
        share = _share(key_words(case.expected_answer), key_words(answer.answer))
        return MetricResult(
            name="correctness",
            score=_verdict(share),
            reason=f"{share:.0%} of the expected words are in the answer",
        )
