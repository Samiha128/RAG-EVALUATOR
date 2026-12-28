"""Retrieval metrics. No LLM: we know where the right sentences are in the documents,
so we check whether the retrieved chunks cover them. Free, exact and repeatable."""

from dataclasses import dataclass

from ..ingestion import Document
from ..retrieval import RetrievedChunk
from ..testset import EvalCase
from .results import MetricResult


class EvidenceError(ValueError):
    """The test set does not match the documents."""


@dataclass(frozen=True)
class Span:
    source: str
    start: int
    end: int


# One item per ground-truth sentence: all the places where that sentence appears.
Evidence = list[list[Span]]


def find_evidence(case: EvalCase, documents: list[Document]) -> Evidence:
    evidence = []
    for sentence in case.ground_truth_context:
        spans = []
        for doc in documents:
            start = doc.text.find(sentence) if sentence.strip() else -1
            while start != -1:
                spans.append(Span(doc.source, start, start + len(sentence)))
                start = doc.text.find(sentence, start + 1)
        if not spans:
            raise EvidenceError(f"{case.id}: not found in the documents: {sentence!r}")
        evidence.append(spans)
    return evidence


def _covered(span: Span, contexts: list[RetrievedChunk]) -> float:
    """Share of the sentence found in the chunks (a sentence can be cut in two chunks)."""
    covered = set()
    for c in contexts:
        if c.chunk.source == span.source:
            covered.update(range(max(span.start, c.chunk.start), min(span.end, c.chunk.end)))
    return len(covered) / (span.end - span.start)


def context_recall(evidence: Evidence, contexts: list[RetrievedChunk]) -> MetricResult:
    """How much of the needed information was retrieved."""
    if not evidence:
        return MetricResult(name="context_recall", reason="no ground truth context")
    shares = [max(_covered(span, contexts) for span in spans) for spans in evidence]
    complete = sum(s == 1 for s in shares)
    return MetricResult(
        name="context_recall",
        score=sum(shares) / len(shares),
        reason=f"{complete}/{len(shares)} needed passages fully retrieved",
    )


def context_precision(evidence: Evidence, contexts: list[RetrievedChunk]) -> MetricResult:
    """Are the useful chunks ranked first? (average precision over the ranking)"""
    if not evidence:
        return MetricResult(name="context_precision", reason="no ground truth context")
    useful = [
        # Half of the sentence, so that a few overlapping words do not count.
        any(_covered(span, [c]) >= 0.5 for spans in evidence for span in spans)
        for c in contexts
    ]
    precisions = [sum(useful[: i + 1]) / (i + 1) for i, u in enumerate(useful) if u]
    ranks = ", ".join(str(i) for i, u in enumerate(useful, start=1) if u)
    return MetricResult(
        name="context_precision",
        score=sum(precisions) / len(precisions) if precisions else 0.0,
        reason=f"useful chunks at rank {ranks}" if ranks else "no useful chunk retrieved",
    )
