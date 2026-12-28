import type { EvaluatorApi } from "./client";
import { ApiError } from "./client";
import type {
  Chunk,
  ChunkingConfig,
  Dataset,
  Run,
  RunConfig,
  TestSet,
  TextDocument,
} from "./types";

/** Talks to backend/src/ragscope/api/app.py. One method for each endpoint. */
export class HttpApi implements EvaluatorApi {
  async getDemoDataset(): Promise<Dataset> {
    const data = await request<{ documents: TextDocument[]; test_set: TestSet }>(
      "/api/demo-dataset",
    );
    return { documents: data.documents, testSet: data.test_set };
  }

  previewChunks(documents: TextDocument[], chunking: ChunkingConfig, signal?: AbortSignal) {
    return request<Chunk[]>("/api/chunks/preview", { ...post({ documents, chunking }), signal });
  }

  startRun(config: RunConfig, { documents, testSet }: Dataset) {
    return request<Run>("/api/runs", post({ config, documents, test_set: testSet }));
  }

  getRun(id: string) {
    return request<Run>(`/api/runs/${encodeURIComponent(id)}`);
  }

  listRuns() {
    return request<Run[]>("/api/runs");
  }
}

function post(body: unknown): RequestInit {
  return {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  };
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(path, init);
  } catch (e) {
    if (init?.signal?.aborted) throw e; // cancelled by us, not a failure
    throw new ApiError(NO_ANSWER, null);
  }
  if (response.ok) return response.json();

  const detail = await response.json().then(
    (body) => body?.detail,
    () => undefined, // not JSON: the answer comes from the proxy, not from the backend
  );
  if (detail === undefined) throw new ApiError(NO_ANSWER, null);
  throw new ApiError(explain(detail), response.status);
}

const NO_ANSWER = "The backend does not answer, or it crashed. Look at its terminal.";

/** FastAPI sends a sentence, or a list of the fields that are wrong. */
function explain(detail: unknown): string {
  if (!Array.isArray(detail)) return String(detail);
  return detail
    .map(({ loc, msg }: { loc: (string | number)[]; msg: string }) => {
      const field = loc.filter((part) => part !== "body").join(" > ");
      return field ? `${field}: ${msg}` : msg;
    })
    .join("\n");
}
