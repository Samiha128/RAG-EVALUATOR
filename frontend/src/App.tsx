import { useCallback, useEffect, useState } from "react";
import { Navigate, NavLink, Route, Routes, useLocation } from "react-router";
import { api } from "./api";
import type { Dataset } from "./api/types";
import { useRuns } from "./api/useRuns";
import { INITIAL_DRAFT } from "./domain/draft";
import { ComparePage } from "./pages/ComparePage";
import { NewRunPage } from "./pages/NewRunPage";
import { QuestionPage } from "./pages/QuestionPage";
import { RunPage } from "./pages/RunPage";
import { RunsPage } from "./pages/RunsPage";

export function App() {
  // Kept here, above the pages, so the form survives a visit to another tab.
  const [draft, setDraft] = useState(INITIAL_DRAFT);
  const [dataset, setDataset] = useState<Dataset | null>(null);
  const { runs, load: loadRuns, start, connectionLost } = useRuns();
  const [error, setError] = useState<string | null>(null);

  const { pathname } = useLocation();
  useEffect(() => {
    window.scrollTo(0, 0);
  }, [pathname]);

  const load = useCallback(async () => {
    setError(null);
    try {
      const [demo] = await Promise.all([api.getDemoDataset(), loadRuns()]);
      setDataset(demo);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  }, [loadRuns]);

  useEffect(() => {
    void load();
  }, [load]);

  return (
    <>
      <header className="topbar">
        <NavLink to="/new" className="brand">
          Rag<span>scope</span>
        </NavLink>
        <nav>
          <NavLink to="/new">New run</NavLink>
          <NavLink to="/runs">Runs</NavLink>
          <NavLink to="/compare">Compare</NavLink>
        </nav>
        {connectionLost && (
          <span className="lost" role="status">
            Connection lost, trying again…
          </span>
        )}
      </header>
      {error ? (
        <main className="page">
          <h1>The page could not load</h1>
          <p>{error}</p>
          <p>
            To start it, from the <code>backend</code> folder:
          </p>
          <pre>uv run uvicorn ragscope.api.app:app --reload</pre>
          <div>
            <button type="button" className="button primary" onClick={load}>
              Try again
            </button>
          </div>
        </main>
      ) : !dataset || !runs ? (
        <main className="page">Loading…</main>
      ) : (
        <Routes>
          <Route path="/new" element={<Navigate to="/new/documents" replace />} />
          <Route
            path="/new/:step"
            element={
              <NewRunPage
                draft={draft}
                setDraft={setDraft}
                dataset={dataset}
                setDataset={setDataset}
                startRun={start}
              />
            }
          />
          <Route path="/runs" element={<RunsPage runs={runs} />} />
          <Route path="/runs/:runId" element={<RunPage runs={runs} />} />
          <Route path="/runs/:runId/questions/:caseId" element={<QuestionPage runs={runs} />} />
          <Route path="/compare" element={<ComparePage runs={runs} />} />
          <Route path="*" element={<Navigate to="/new" replace />} />
        </Routes>
      )}
    </>
  );
}
