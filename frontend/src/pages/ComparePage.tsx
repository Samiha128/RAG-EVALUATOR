import { Link, useSearchParams } from "react-router";
import type { Run } from "../api/types";
import { isFinished, METRICS } from "../api/types";
import { EmptyRuns } from "../components/EmptyRuns";
import { MockNotice } from "../components/MockNotice";
import { Score } from "../components/Score";
import { changedSettings, differences, winners } from "../domain/compare";
import { formatCost, formatScore, formatSeconds, METRIC_LABEL } from "../domain/format";

export function ComparePage({ runs: all }: { runs: Run[] }) {
  const runs = all.filter(isFinished);
  const [params, setParams] = useSearchParams();
  const asked = params.getAll("run");
  // Opened from the menu, nothing is selected yet: start with the latest runs.
  const ids = asked.length ? asked : runs.slice(0, 2).map((r) => r.id);
  const selected = ids.flatMap((id) => runs.find((r) => r.id === id) ?? []);
  const others = runs.filter((r) => !selected.includes(r));
  const choose = (list: string[]) => setParams({ run: list }, { replace: true });

  if (selected.length === 0) {
    return (
      <main className="page">
        <h1>Compare</h1>
        <EmptyRuns />
      </main>
    );
  }

  const reports = selected.map((r) => r.report);
  const changed = changedSettings(reports.map((r) => r.config));
  const rows = differences(reports);
  const questions = new Set(rows.map((r) => r.caseId)).size;
  const sameTestSet = new Set(reports.map((r) => r.test_set)).size < 2;

  return (
    <main className="page">
      <div className="section-head">
        <div>
          <h1>{selected.length === 1 ? "Compare" : `Compare ${selected.length} runs`}</h1>
          {selected.length === 1 && (
            <p className="muted">
              {others.length ? "Add a run to compare it with." : "Start a second run to compare."}
            </p>
          )}
          {selected.length > 1 && (
            <p className="muted">
              {changed.length === 0
                ? "These scores were made with the same settings."
                : `What changes: ${changed.join(", ")}.`}
              {changed.length > 1 &&
                " More than one setting changes, so you cannot tell which one made the difference."}
            </p>
          )}
        </div>
        {others.length > 0 && (
          <select
            aria-label="Add a run"
            value=""
            onChange={(e) => choose([...selected.map((r) => r.id), e.target.value])}
          >
            <option value="" disabled>
              Add a run
            </option>
            {others.map((r) => (
              <option key={r.id} value={r.id}>
                {r.name}
              </option>
            ))}
          </select>
        )}
      </div>
      <MockNotice runs={selected} />
      {!sameTestSet && (
        <p className="notice bad">These runs did not answer the same questions. The averages cannot be compared.</p>
      )}
      {changed.includes("judge model") && (
        <p className="notice bad">The judge is not the same, so a difference may come from the judge.</p>
      )}
      <div className="scroll">
        <table className="compare">
          <thead>
            <tr>
              <th>Average score</th>
              {selected.map((r) => (
                <th key={r.id}>
                  <Link to={`/runs/${r.id}`}>{r.name}</Link>
                  {selected.length > 1 && (
                    <button
                      type="button"
                      className="link"
                      aria-label={`Remove ${r.name}`}
                      onClick={() => choose(selected.filter((x) => x !== r).map((x) => x.id))}
                    >
                      Remove
                    </button>
                  )}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {METRICS.map((m) => {
              const values = reports.map((r) => r.summary[m]?.average);
              const best = winners(values);
              return (
                <tr key={m}>
                  <th scope="row">{METRIC_LABEL[m]}</th>
                  {values.map((v, i) => (
                    <td key={selected[i]!.id}>
                      <div className={`bar ${best[i] ? "best" : ""}`}>
                        <span>{formatScore(v)}</span>
                        <i>
                          <i style={{ width: `${(v ?? 0) * 100}%` }} />
                        </i>
                      </div>
                    </td>
                  ))}
                </tr>
              );
            })}
            <tr>
              <th scope="row">Latency, average</th>
              {reports.map((r, i) => (
                <td key={selected[i]!.id}>
                  {r.performance ? formatSeconds(r.performance.total_seconds.average) : "n/a"}
                </td>
              ))}
            </tr>
            <tr>
              <th scope="row">Cost per question</th>
              {reports.map((r, i) => (
                <td key={selected[i]!.id}>
                  {r.performance ? formatCost(r.performance.cost_per_question) : "n/a"}
                </td>
              ))}
            </tr>
          </tbody>
        </table>
      </div>
      {selected.length > 1 && (
        <>
          <h2>
            Questions where the scores differ: {questions} of {reports[0]!.results.length}
          </h2>
          {rows.length > 0 && (
            <div className="scroll">
              <table>
                <thead>
                  <tr>
                    <th>Question</th>
                    <th>Metric</th>
                    {selected.map((r) => (
                      <th key={r.id} className="num">
                        {r.name}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {rows.map((row, i) => (
                    <tr key={`${row.caseId}-${row.metric}`}>
                      <td>{rows[i - 1]?.caseId === row.caseId ? "" : row.question}</td>
                      <td>{METRIC_LABEL[row.metric]}</td>
                      {row.scores.map((score, k) => (
                        <td key={selected[k]!.id} className="num">
                          <Link to={`/runs/${selected[k]!.id}/questions/${row.caseId}`}>
                            <Score value={score} />
                          </Link>
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </>
      )}
    </main>
  );
}
