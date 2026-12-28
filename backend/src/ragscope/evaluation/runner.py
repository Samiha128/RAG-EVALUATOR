import os
import time
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor

from ..config import MetricName, RunConfig
from ..embeddings import create_embedder
from ..extraction import create_extractor
from ..generation import RagPipeline, create_chat_model, create_generator
from ..ingestion import Document
from ..provider_api import ProviderError
from ..retrieval import VectorStore, build_index, create_retriever
from ..retrieval.indexing import compute_index_id
from ..testset import EvalCase, EvalSet
from .context_metrics import Evidence, context_precision, context_recall, find_evidence
from .judge import Judge
from .mock_judge import MockJudge
from .results import CaseResult, EvalReport, IndexStats, MetricResult


def _ask(pipeline: RagPipeline, case: EvalCase) -> CaseResult:
    try:
        return CaseResult(case=case, answer=pipeline.ask(case.question))
    except ProviderError as e:
        return CaseResult(case=case, error=str(e))


def _score(
    name: MetricName, judge: Judge | MockJudge, evidence: Evidence, result: CaseResult
) -> MetricResult:
    match name:
        case "context_recall":
            return context_recall(evidence, result.answer.contexts)
        case "context_precision":
            return context_precision(evidence, result.answer.contexts)
        case "faithfulness":
            return judge.faithfulness(result.case, result.answer)
        case "answer_relevancy":
            return judge.answer_relevancy(result.case, result.answer)
        case "correctness":
            return judge.correctness(result.case, result.answer)


def evaluate(
    pipeline: RagPipeline,
    judge: Judge | MockJudge,
    metrics: list[MetricName],
    test_set: EvalSet,
    documents: list[Document],
    on_progress: Callable[[str], None] = lambda _: None,
) -> list[CaseResult]:
    # First, so that a test set that does not match the documents costs nothing.
    evidence = [find_evidence(case, documents) for case in test_set.test_cases]

    # One question at a time: running them together would distort the response times.
    results = []
    for i, case in enumerate(test_set.test_cases, start=1):
        on_progress(f"answering {i}/{len(test_set.test_cases)}")
        results.append(_ask(pipeline, case))

    # The judge is not timed, so its calls can run together.
    with ThreadPoolExecutor(max_workers=6) as pool:
        jobs = [
            (result, pool.submit(_score, name, judge, spans, result))
            for result, spans in zip(results, evidence, strict=True)
            if result.answer is not None
            for name in metrics
        ]
        for i, (result, job) in enumerate(jobs, start=1):
            on_progress(f"scoring {i}/{len(jobs)}")
            result.metrics.append(job.result())
    return results


def run_evaluation(
    config: RunConfig,
    documents: list[Document],
    test_set: EvalSet,
    store: VectorStore,
    env: Mapping[str, str] = os.environ,
    on_progress: Callable[[str], None] = lambda _: None,
) -> EvalReport:
    """The whole evaluation, from the user's config to the report."""
    # Create every client first: a missing key must fail before we pay for anything.
    embedder = create_embedder(config.embedding, env) if config.embedding else None
    extractor = create_extractor(config.extraction, env) if config.extraction else None
    generator = create_generator(config.generation, env)
    if config.judge.provider == "mock":
        judge = MockJudge()
    else:
        judge = Judge(create_chat_model(config.judge, "JUDGE_API_KEY", env))
    for case in test_set.test_cases:
        find_evidence(case, documents)

    on_progress("indexing")
    reused = store.has_index(compute_index_id(documents, config))
    start = time.perf_counter()
    index_id = build_index(documents, config, embedder, store, extractor, on_progress)
    index = IndexStats(
        id=index_id,
        reused=reused,
        seconds=time.perf_counter() - start,
        chunks=len(store.load_chunks(index_id)),
        embedding_tokens=embedder.tokens_used if embedder else 0,
        extraction_input_tokens=extractor.input_tokens if extractor else 0,
        extraction_output_tokens=extractor.output_tokens if extractor else 0,
    )
    pipeline = RagPipeline(
        create_retriever(config, store, embedder, index_id),
        generator,
        config.generation.system_prompt,
        config.retrieval.top_k,
    )
    results = evaluate(pipeline, judge, config.judge.metrics, test_set, documents, on_progress)
    return EvalReport(
        config=config,
        test_set=test_set.name,
        index=index,
        query_embedding_tokens=embedder.tokens_used - index.embedding_tokens if embedder else 0,
        results=results,
    )
