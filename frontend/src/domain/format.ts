import type { MetricName, Mode, RunConfig } from "../api/types";

export const METRIC_LABEL: Record<MetricName, string> = {
  faithfulness: "Faithfulness",
  answer_relevancy: "Answer relevancy",
  context_precision: "Context precision",
  context_recall: "Context recall",
  correctness: "Correctness",
};

export const METRIC_HELP: Record<MetricName, string> = {
  faithfulness: "Is everything in the answer supported by the chunks?",
  answer_relevancy: "Does the answer address the question?",
  context_precision: "Do the useful chunks come first?",
  context_recall: "Did the search find every passage it needed?",
  correctness: "Does the answer match the expected one?",
};

export const MODE_LABEL: Record<Mode, string> = {
  sparse: "Sparse",
  dense: "Dense",
  hybrid: "Hybrid",
  graph: "Graph",
};

export const formatScore = (score: number | null | undefined) =>
  score == null ? "n/a" : score.toFixed(2);

export function formatSeconds(seconds: number): string {
  if (seconds < 0.001) return "< 1 ms";
  if (seconds < 1) return `${Math.round(seconds * 1000)} ms`;
  return `${seconds.toFixed(1)} s`;
}

export function formatCost(dollars: number | null): string {
  if (dollars === null) return "unknown";
  if (dollars === 0) return "$0.00";
  return dollars < 0.0001 ? "< $0.0001" : `$${dollars.toFixed(4)}`;
}

export const describeConfig = (c: RunConfig) =>
  `${MODE_LABEL[c.retrieval.mode]}, top ${c.retrieval.top_k}, chunks ${c.chunking.size} / ${c.chunking.overlap}`;

export const usesMock = (c: RunConfig) =>
  [c.embedding, c.extraction, c.generation, c.judge].some((m) => m?.provider === "mock");

/** The backend says "answering 4/10". `share` is null when there is nothing to count. */
export function describeProgress(progress: string): { text: string; share: number | null } {
  const [, step, done, total] = /^(\w+) (\d+)\/(\d+)$/.exec(progress) ?? [];
  if (step === "answering") {
    return { text: `Answering question ${done} of ${total}`, share: Number(done) / Number(total) };
  }
  if (step === "extracting") {
    return { text: `Building the graph, chunk ${done} of ${total}`, share: Number(done) / Number(total) };
  }
  if (step === "scoring") {
    return { text: `Scoring ${done} of ${total}`, share: Number(done) / Number(total) };
  }
  if (progress === "indexing") return { text: "Cutting and indexing the documents", share: null };
  return { text: "Waiting for its turn", share: null };
}
