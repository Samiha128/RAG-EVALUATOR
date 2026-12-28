import { useCallback, useEffect, useState } from "react";
import { api } from "./index";
import { ApiError } from "./client";
import type { Dataset, Run, RunConfig } from "./types";

const POLL_MS = 2000;

/** The list of runs. It keeps asking the backend about those that are not finished. */
export function useRuns() {
  const [runs, setRuns] = useState<Run[] | null>(null);
  const [connectionLost, setConnectionLost] = useState(false);

  useEffect(() => {
    const running = runs?.filter((r) => r.status === "running") ?? [];
    if (running.length === 0) return;
    let current = true;
    const timer = setTimeout(async () => {
      const news = await Promise.all(running.map(ask));
      if (!current) return;
      setConnectionLost(news.includes(null));
      // Always a new list, even without news: this is what starts the next timer.
      setRuns((list) => list!.map((r) => news.find((n) => n?.id === r.id) ?? r));
    }, POLL_MS);
    return () => {
      current = false;
      clearTimeout(timer);
    };
  }, [runs]);

  const load = useCallback(async () => setRuns(await api.listRuns()), []);

  const start = useCallback(async (config: RunConfig, dataset: Dataset) => {
    const run = await api.startRun(config, dataset);
    setRuns((list) => [run, ...(list ?? [])]);
    return run;
  }, []);

  return { runs, load, start, connectionLost };
}

/** null: no answer this time, ask again later. */
async function ask(run: Run): Promise<Run | null> {
  try {
    return await api.getRun(run.id);
  } catch (e) {
    if (e instanceof ApiError && e.status === 404) {
      const error = "The backend restarted before the end. Start the run again.";
      return { id: run.id, name: run.name, status: "failed", error };
    }
    return null;
  }
}
