import type { MetricResult } from "../api/types";
import { formatScore } from "../domain/format";

export function Score({ value }: { value: number | null | undefined }) {
  const level = value == null ? "none" : value >= 0.8 ? "good" : value >= 0.5 ? "mid" : "bad";
  return <span className={`score ${level}`}>{formatScore(value)}</span>;
}

/** A metric that failed is not a 0: it is shown as an error. */
export function MetricScore({ metric }: { metric: MetricResult | undefined }) {
  if (metric?.error) return <span className="score error">error</span>;
  return <Score value={metric?.score} />;
}
