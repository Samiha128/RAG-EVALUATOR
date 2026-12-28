import { useState } from "react";
import { Link, useNavigate } from "react-router";
import type { Run } from "../api/types";
import { isFinished, METRICS } from "../api/types";
import { EmptyRuns } from "../components/EmptyRuns";
import { Score } from "../components/Score";
import { describeConfig, describeProgress, METRIC_LABEL, usesMock } from "../domain/format";

export function RunsPage({ runs }: { runs: Run[] }) {
  const navigate = useNavigate();
  const [selected, setSelected] = useState<string[]>([]);
  const toggle = (id: string) =>
    setSelected(selected.includes(id) ? selected.filter((x) => x !== id) : [...selected, id]);

  if (runs.length === 0) {
    return (
      <main className="page">
        <h1>Runs</h1>
        <EmptyRuns />
      </main>
    );
  }

  return (
    <main className="page">
      <div className="section-head">
        <div>
          <h1>Runs</h1>
          <p className="muted">Select two runs or more to compare them.</p>
        </div>
        <button
          type="button"
          className="button primary"
          disabled={selected.length < 2}
          onClick={() => navigate(`/compare?${selected.map((id) => `run=${id}`).join("&")}`)}
        >
          Compare {selected.length > 1 ? `${selected.length} runs` : ""}
        </button>
      </div>
      <div className="scroll">
        <table>
          <thead>
            <tr>
              <th>
                <span className="visually-hidden">Select</span>
              </th>
              <th>Run</th>
              {METRICS.map((m) => (
                <th key={m} className="num">
                  {METRIC_LABEL[m]}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {runs.map((run) => (
              <tr key={run.id}>
                <td>
                  <input
                    type="checkbox"
                    aria-label={`Select ${run.name}`}
                    disabled={!isFinished(run)}
                    checked={selected.includes(run.id)}
                    onChange={() => toggle(run.id)}
                  />
                </td>
                <td>
                  <Link to={`/runs/${run.id}`}>{run.name}</Link>
                  <div className="muted">
                    {run.status === "done" &&
                      `${describeConfig(run.report.config)}${usesMock(run.report.config) ? ", mock" : ""}`}
                    {run.status === "running" && describeProgress(run.progress).text}
                    {run.status === "failed" && <strong className="failed">Failed</strong>}
                  </div>
                </td>
                {METRICS.map((m) => (
                  <td key={m} className="num">
                    {isFinished(run) && <Score value={run.report.summary[m]?.average} />}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </main>
  );
}
