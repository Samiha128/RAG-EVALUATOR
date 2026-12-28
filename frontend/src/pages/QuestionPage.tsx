import type { ReactNode } from "react";
import { Link, useParams } from "react-router";
import type { Run } from "../api/types";
import { isFinished } from "../api/types";
import { MetricScore } from "../components/Score";
import { markPassages } from "../domain/highlight";
import { METRIC_LABEL } from "../domain/format";
import { NotFound } from "./NotFound";

export function QuestionPage({ runs }: { runs: Run[] }) {
  const { runId, caseId } = useParams();
  const run = runs.filter(isFinished).find((r) => r.id === runId);
  const results = run?.report.results ?? [];
  const index = results.findIndex((r) => r.case.id === caseId);
  const result = results[index];
  if (!run || !result) return <NotFound />;

  const link = (i: number, label: string): ReactNode => {
    const target = results[i];
    if (!target) return <span />;
    return (
      <Link className="button" to={`/runs/${run.id}/questions/${target.case.id}`}>
        {label}
      </Link>
    );
  };
  const contexts = result.answer?.contexts ?? [];
  const needed = result.case.ground_truth_context;

  return (
    <main className="question">
      <section className="question-main">
        <p className="muted">
          <Link to={`/runs/${run.id}`}>{run.name}</Link>, question {index + 1} of {results.length}
        </p>
        <h1>{result.case.question}</h1>
        <h2>Answer from the RAG</h2>
        {result.answer ? (
          <p className="answer">{result.answer.answer}</p>
        ) : (
          <p className="notice bad">The RAG failed: {result.error}</p>
        )}
        <h2>Expected answer</h2>
        <p className="answer">{result.case.expected_answer}</p>
        <h2>Scores and reasons</h2>
        <ul className="reasons">
          {result.metrics.map((m) => (
            <li key={m.name}>
              <span>{METRIC_LABEL[m.name]}</span>
              <MetricScore metric={m} />
              <span className="muted">{m.error ?? m.reason}</span>
            </li>
          ))}
        </ul>
        <div className="wizard-foot">
          {link(index - 1, "Previous")}
          {link(index + 1, "Next question")}
        </div>
      </section>
      <section className="preview">
        <div className="section-head">
          <h2>What the search found</h2>
          {needed.length > 0 && <mark className="key">Passage needed to answer</mark>}
        </div>
        {needed.length === 0 && (
          <p>The documents have no answer to this question. The RAG should say so.</p>
        )}
        {contexts.map(({ chunk, score, linked_by }, i) => (
          <article key={`${chunk.source}-${chunk.index}`} className="chunk">
            <div className="section-head">
              <h3>
                {i + 1}. {chunk.source}
              </h3>
              <span className="muted">
                {linked_by ? `linked by "${linked_by}"` : `score ${score.toFixed(4)}`}
              </span>
            </div>
            <p>
              {markPassages(chunk.text, needed).map((part, k) =>
                part.marked ? <mark key={k}>{part.text}</mark> : <span key={k}>{part.text}</span>,
              )}
            </p>
          </article>
        ))}
      </section>
    </main>
  );
}
