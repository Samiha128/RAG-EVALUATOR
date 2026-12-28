// The same shapes as the backend. Field names stay in snake_case because this is the
// JSON that the API and the CLI read (RunConfig) and write (EvalReport).

export type Mode = "sparse" | "dense" | "hybrid" | "graph";
export type Provider = "openai_compatible" | "mock";

export const METRICS = [
  "faithfulness",
  "answer_relevancy",
  "context_precision",
  "context_recall",
  "correctness",
] as const;
export type MetricName = (typeof METRICS)[number];

export interface ChunkingConfig {
  size: number;
  overlap: number;
}

export interface ModelRef {
  provider: Provider;
  base_url?: string;
  model: string;
  /** Free plans refuse fast calls: the backend waits between them. */
  requests_per_minute?: number | null;
  reasoning_effort?: "low" | "medium" | "high" | null;
}

export interface RetrievalConfig {
  mode: Mode;
  top_k: number;
  /** Hybrid only. The sparse weight is 1 minus this. */
  dense_weight?: number;
  /** Graph only: chunks found by dense search, where the graph search starts. */
  entry_k?: number;
  /** Graph only: relations to follow. */
  hops?: number;
}

export interface RunConfig {
  name: string;
  chunking: ChunkingConfig;
  /** Absent for sparse: the backend refuses an embedding that is never used. */
  embedding?: ModelRef | null;
  /** Graph only: the LLM that finds the entities and relations. */
  extraction?: ModelRef | null;
  retrieval: RetrievalConfig;
  generation: ModelRef;
  judge: ModelRef;
}

export interface TextDocument {
  source: string;
  text: string;
}

export interface EvalCase {
  id: string;
  question: string;
  expected_answer: string;
  ground_truth_context: string[];
  category?: string;
}

export interface TestSet {
  name: string;
  test_cases: EvalCase[];
}

export interface Dataset {
  documents: TextDocument[];
  testSet: TestSet;
}

export interface Chunk {
  text: string;
  source: string;
  index: number;
  start: number;
  end: number;
}

export interface RetrievedChunk {
  chunk: Chunk;
  score: number;
  /** Graph only: the entity that led here. Missing in reports made before the graph. */
  linked_by?: string;
}

export interface MetricResult {
  name: MetricName;
  /** null: the metric does not apply, or it failed (then `error` is set). */
  score: number | null;
  reason: string;
  error: string | null;
}

export interface CaseResult {
  case: EvalCase;
  answer: { answer: string; contexts: RetrievedChunk[] } | null;
  error: string | null;
  metrics: MetricResult[];
}

export interface Latency {
  average: number;
  p95: number;
}

export interface EvalReport {
  config: RunConfig;
  test_set: string;
  created_at: string;
  index: { chunks: number };
  results: CaseResult[];
  summary: Partial<Record<MetricName, { average: number | null; scored: number; errors: number }>>;
  performance: {
    total_seconds: Latency;
    input_tokens_per_question: number;
    output_tokens_per_question: number;
    /** null: unknown, never shown as 0. */
    cost_per_question: number | null;
    index_cost: number | null;
    judge_cost: number | null;
  } | null;
}

/** What the backend says about a run. `status` decides which field is filled. */
export type Run = { id: string; name: string } & (
  | { status: "running"; progress: string }
  | { status: "failed"; error: string }
  | { status: "done"; report: EvalReport }
);
export type FinishedRun = Extract<Run, { status: "done" }>;

export const isFinished = (run: Run): run is FinishedRun => run.status === "done";
