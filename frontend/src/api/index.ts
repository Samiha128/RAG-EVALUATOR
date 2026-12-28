import type { EvaluatorApi } from "./client";
import { HttpApi } from "./http";

// The only place that chooses the implementation.
export const api: EvaluatorApi = new HttpApi();
