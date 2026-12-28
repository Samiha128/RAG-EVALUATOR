import { Link, useParams } from "react-router";
import type { EvalReport, FinishedRun, Run } from "../api/types";
import { METRICS } from "../api/types";
import { MockNotice } from "../components/MockNotice";
import { MetricScore } from "../components/Score";
import {
  describeConfig,
  describeProgress,
  formatCost,
  formatScore,
  formatSeconds,
  METRIC_HELP,
  METRIC_LABEL,
} from "../domain/format";
import { NotFound } from "./NotFound";

export function RunPage({ runs }: { runs: Run[] }) {
  const { runId } = useParams();
  const run = runs.find((r) => r.id === runId);
  if (!run) return <NotFound />;
  if (run.status === "running") return <Running name={run.name} progress={run.progress} />;
  if (run.status === "failed") return <Failed name={run.name} error={run.error} />;
  return <Results run={run} />;
}

function Running({ name, progress }: { name: string; progress: string }) {
  const { text, share } = describeProgress(progress);
  return (
    <main className="page">
      <h1>{name}</h1>
      <div className="progress" role="status">
        <p>{text}</p>
        <progress aria-label="Progress" value={share ?? undefined} />
        <p className="muted">You can leave this page. The run continues in the backend.</p>
      </div>
    </main>
  );
}

function Failed({ name, error }: { name: string; error: string }) {
  return (
    <main className="page">
      <h1>{name}</h1>
      <p className="notice bad" role="alert">
        <strong>The run failed.</strong> {error}
      </p>
      <div>
        <Link className="button primary" to="/new/review">
          Back to the settings
        </Link>
      </div>
    </main>
  );
}

function Results({ run }: { run: FinishedRun }) {
  const { report } = run;
  const failed = report.results.filter((r) => r.error).length;

  return (
    <main className="page">
      <div className="section-head">
        <div>
          <h1>{run.name}</h1>
          <p className="muted">
            {describeConfig(report.config)}, {report.results.length} questions
          </p>
        </div>
        <Link className="button primary" to={`/compare?run=${run.id}`}>
          Compare
        </Link>
      </div>
      <MockNotice runs={[run]} />
      {failed > 0 && (
        <p className="notice bad">
          {failed} questions failed and have no score. They are not counted as 0.
        </p>
      )}
      <dl className="kpis">
        {METRICS.map((m) => {
          const summary = report.summary[m];
          return (
            <div key={m}>
              <dt>{METRIC_LABEL[m]}</dt>
              <dd className="big">{formatScore(summary?.average)}</dd>
              <dd className="muted">{METRIC_HELP[m]}</dd>
              <dd className="muted">
                {summary?.scored ?? 0} of {report.results.length} questions scored
                {summary?.errors ? `, ${summary.errors} errors` : ""}
              </dd>
            </div>
          );
        })}
      </dl>
      {report.performance && <PerformanceLine performance={report.performance} />}
      <div className="scroll">
        <table>
          <thead>
            <tr>
              <th>Question</th>
              {METRICS.map((m) => (
                <th key={m} className="num">
                  {METRIC_LABEL[m]}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {report.results.map((r) => (
              <tr key={r.case.id}>
                <td>
                  <Link to={`/runs/${run.id}/questions/${r.case.id}`}>{r.case.question}</Link>
                </td>
                {METRICS.map((m) => (
                  <td key={m} className="num">
                    {r.error ? (
                      <span className="score error">error</span>
                    ) : (
                      <MetricScore metric={r.metrics.find((x) => x.name === m)} />
                    )}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="muted">
        n/a: the metric does not apply to this question, so it is not in the average.
      </p>
    </main>
  );
}

function PerformanceLine({ performance: p }: { performance: NonNullable<EvalReport["performance"]> }) {
  const tokens = Math.round(p.input_tokens_per_question + p.output_tokens_per_question);
  const items = [
    ["Latency, average", formatSeconds(p.total_seconds.average)],
    ["Latency, p95", formatSeconds(p.total_seconds.p95)],
    ["Tokens per question", tokens.toLocaleString("en")],
    ["Cost per question", formatCost(p.cost_per_question)],
    ["Index cost, once", formatCost(p.index_cost)],
    ["Judge cost, whole run", formatCost(p.judge_cost)],
  ];
  return (
    <dl className="facts">
      {items.map(([label, value]) => (
        <div key={label}>
          <dt>{label}</dt>
          <dd>{value}</dd>
        </div>
      ))}
    </dl>
  );
}
