import math
from datetime import UTC, datetime
from statistics import mean

from pydantic import BaseModel, Field, computed_field

from ..config import MetricName, ModelRef, RunConfig
from ..generation import RagAnswer
from ..testset import EvalCase


class MetricResult(BaseModel):
    """`score` is None when the metric does not apply, or when it failed (see `error`)."""

    name: MetricName
    score: float | None = Field(default=None, ge=0.0, le=1.0)
    reason: str = ""
    error: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0


class CaseResult(BaseModel):
    case: EvalCase
    answer: RagAnswer | None = None
    error: str | None = None  # the RAG itself failed, so there is nothing to score
    metrics: list[MetricResult] = Field(default_factory=list)


class MetricSummary(BaseModel):
    average: float | None
    scored: int  # how many questions the average is based on
    errors: int


class IndexStats(BaseModel):
    id: str
    chunks: int
    reused: bool  # already built by an earlier run, so `seconds` is not the build time
    seconds: float
    embedding_tokens: int = 0
    extraction_input_tokens: int = 0  # graph only
    extraction_output_tokens: int = 0


class Latency(BaseModel):
    average: float
    p95: float  # 95% of the questions were at least this fast


class Performance(BaseModel):
    """What the RAG costs in time and money. The judge is kept apart: it is only the
    price of evaluating, users of the RAG never pay it."""

    retrieval_seconds: Latency
    generation_seconds: Latency
    total_seconds: Latency
    input_tokens_per_question: float
    output_tokens_per_question: float
    # In dollars. None = unknown (no price in the config, or no token count received).
    cost_per_question: float | None
    index_cost: float | None
    judge_cost: float | None


def _latency(seconds: list[float]) -> Latency:
    rank = math.ceil(0.95 * len(seconds))
    return Latency(average=mean(seconds), p95=sorted(seconds)[rank - 1])


class EvalReport(BaseModel):
    config: RunConfig
    test_set: str
    index: IndexStats
    query_embedding_tokens: int = 0
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    results: list[CaseResult]

    @computed_field
    @property
    def summary(self) -> dict[str, MetricSummary]:
        summary = {}
        for name in self.config.judge.metrics:
            found = [m for r in self.results for m in r.metrics if m.name == name]
            scores = [m.score for m in found if m.score is not None]
            summary[name] = MetricSummary(
                average=mean(scores) if scores else None,
                scored=len(scores),
                errors=sum(m.error is not None for m in found),
            )
        return summary

    @computed_field
    @property
    def performance(self) -> Performance | None:
        """None when no question was answered."""
        answers = [r.answer for r in self.results if r.answer is not None]
        if not answers:
            return None
        input_tokens = sum(a.input_tokens for a in answers)
        output_tokens = sum(a.output_tokens for a in answers)
        judged = [m for r in self.results for m in r.metrics]
        generation = self._cost(self.config.generation, input_tokens, output_tokens)
        queries = self._embedding_cost(self.query_embedding_tokens)
        known = generation is not None and queries is not None
        return Performance(
            retrieval_seconds=_latency([a.retrieval_seconds for a in answers]),
            generation_seconds=_latency([a.generation_seconds for a in answers]),
            total_seconds=_latency([a.retrieval_seconds + a.generation_seconds for a in answers]),
            input_tokens_per_question=input_tokens / len(answers),
            output_tokens_per_question=output_tokens / len(answers),
            cost_per_question=(generation + queries) / len(answers) if known else None,
            index_cost=self._index_cost(),
            judge_cost=self._cost(
                self.config.judge,
                sum(m.input_tokens for m in judged),
                sum(m.output_tokens for m in judged),
            ),
        )

    @property
    def failed_cases(self) -> int:
        return sum(r.error is not None for r in self.results)

    def _index_cost(self) -> float | None:
        if self.index.reused:
            return 0.0
        costs = [self._embedding_cost(self.index.embedding_tokens)]
        if self.config.extraction:
            tokens = self.index.extraction_input_tokens, self.index.extraction_output_tokens
            costs.append(self._cost(self.config.extraction, *tokens))
        return None if None in costs else sum(costs)

    def _embedding_cost(self, tokens: int) -> float | None:
        if self.config.embedding is None:
            return 0.0
        return self._cost(self.config.embedding, tokens, 0)

    def _cost(self, model: ModelRef, input_tokens: int, output_tokens: int) -> float | None:
        if model.provider == "mock":
            return 0.0
        price = self.config.prices.get(model.model)
        if price is None or input_tokens == 0:  # 0: the provider did not report the usage
            return None
        return (input_tokens * price.input + output_tokens * price.output) / 1_000_000
