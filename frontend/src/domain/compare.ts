import type { EvalReport, MetricName, ModelRef, RunConfig } from "../api/types";
import { METRICS } from "../api/types";

const model = (m?: ModelRef | null) =>
  !m ? "none" : m.provider === "mock" ? "mock" : `${m.model} (${m.base_url})`;

/** The settings that are not the same in every run. */
export function changedSettings(configs: RunConfig[]): string[] {
  const settings: [string, (c: RunConfig) => unknown][] = [
    ["chunk size", (c) => c.chunking.size],
    ["overlap", (c) => c.chunking.overlap],
    ["retrieval mode", (c) => c.retrieval.mode],
    ["top k", (c) => c.retrieval.top_k],
    ["answer model", (c) => model(c.generation)],
    ["judge model", (c) => model(c.judge)],
  ];
  const changed = settings.filter(([, get]) => new Set(configs.map(get)).size > 1);
  const names = changed.map(([name]) => name);
  // Some settings exist only in some modes: compare the runs that use them.
  const embeddings = configs.filter((c) => c.retrieval.mode !== "sparse");
  if (new Set(embeddings.map((c) => model(c.embedding))).size > 1) names.push("embedding model");
  const hybrids = configs.filter((c) => c.retrieval.mode === "hybrid");
  if (new Set(hybrids.map((c) => c.retrieval.dense_weight ?? 0.5)).size > 1) {
    names.push("dense weight");
  }
  const graphs = configs.filter((c) => c.retrieval.mode === "graph");
  const differ = (get: (c: RunConfig) => unknown) => new Set(graphs.map(get)).size > 1;
  if (differ((c) => c.retrieval.entry_k)) names.push("entry chunks");
  if (differ((c) => c.retrieval.hops)) names.push("hops");
  if (differ((c) => model(c.extraction))) names.push("graph model");
  return names;
}

export interface Difference {
  caseId: string;
  question: string;
  metric: MetricName;
  scores: (number | null)[];
}

/** Questions asked in every run whose score is not the same everywhere. */
export function differences(reports: EvalReport[]): Difference[] {
  const [first, ...others] = reports;
  if (!first) return [];
  return first.results.flatMap(({ case: { id, question } }) => {
    if (!others.every((r) => r.results.some((x) => x.case.id === id))) return [];
    return METRICS.flatMap((metric) => {
      const scores = reports.map((r) => scoreOf(r, id, metric));
      return new Set(scores).size > 1 ? [{ caseId: id, question, metric, scores }] : [];
    });
  });
}

function scoreOf(report: EvalReport, caseId: string, metric: MetricName): number | null {
  const result = report.results.find((r) => r.case.id === caseId);
  return result?.metrics.find((m) => m.name === metric)?.score ?? null;
}

/** True for each value that wins. Nobody wins when all the values are equal on screen. */
export function winners(values: (number | null | undefined)[]): boolean[] {
  const shown = values.map((v) => (v == null ? null : v.toFixed(2)));
  const known = shown.filter((v) => v !== null);
  if (new Set(known).size < 2) return values.map(() => false);
  const best = known.reduce((a, b) => (Number(b) > Number(a) ? b : a));
  return shown.map((v) => v === best);
}
