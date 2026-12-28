import type { Chunk, ChunkingConfig, Dataset, Run, RunConfig, TextDocument } from "./types";

/**
 * Everything the screens need from the outside. Screens only know this interface,
 * never the addresses or the HTTP details.
 */
export interface EvaluatorApi {
  getDemoDataset(): Promise<Dataset>;
  previewChunks(
    documents: TextDocument[],
    chunking: ChunkingConfig,
    signal?: AbortSignal,
  ): Promise<Chunk[]>;
  /** Returns as soon as the run is started. Follow it with getRun. */
  startRun(config: RunConfig, dataset: Dataset): Promise<Run>;
  getRun(id: string): Promise<Run>;
  /** Newest first. */
  listRuns(): Promise<Run[]>;
}

export class ApiError extends Error {
  constructor(
    message: string,
    /** null: no answer from the backend. */
    readonly status: number | null,
  ) {
    super(message);
  }
}
