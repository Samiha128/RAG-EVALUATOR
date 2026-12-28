import type { ChunkingConfig, Mode, ModelRef, RunConfig } from "../api/types";

/** What the user is filling in. It keeps values that the current mode does not use, so
 * switching from hybrid to sparse and back loses nothing. */
export interface Draft {
  name: string;
  chunking: ChunkingConfig;
  mode: Mode;
  topK: number;
  denseWeight: number;
  entryK: number;
  hops: number;
  embedding: ModelRef;
  extraction: ModelRef;
  generation: ModelRef;
  judge: ModelRef;
}

const MOCK: ModelRef = { provider: "mock", model: "mock" };

export const INITIAL_DRAFT: Draft = {
  name: "",
  chunking: { size: 500, overlap: 50 },
  mode: "hybrid",
  topK: 4,
  denseWeight: 0.5,
  entryK: 2,
  hops: 1,
  embedding: MOCK,
  extraction: MOCK,
  generation: MOCK,
  judge: MOCK,
};

export const usesEmbedding = (draft: Draft) => draft.mode !== "sparse";

export const usesGraph = (draft: Draft) => draft.mode === "graph";

/** The backend refuses to start from more chunks than it returns. */
export const entryK = (draft: Draft) => Math.min(draft.entryK, draft.topK);

export const defaultName = (d: Draft) =>
  `${d.mode}-${d.chunking.size}-${d.chunking.overlap}-top${d.topK}`;

/** The backend refuses an overlap that is not smaller than the chunk. */
export function withChunkSize(chunking: ChunkingConfig, size: number): ChunkingConfig {
  return { size, overlap: Math.min(chunking.overlap, size - 1) };
}

export function toRunConfig(draft: Draft): RunConfig {
  return {
    name: draft.name.trim() || defaultName(draft),
    chunking: draft.chunking,
    ...(usesEmbedding(draft) && { embedding: cleanModel(draft.embedding) }),
    ...(usesGraph(draft) && { extraction: cleanModel(draft.extraction) }),
    retrieval: {
      mode: draft.mode,
      top_k: draft.topK,
      ...(draft.mode === "hybrid" && { dense_weight: draft.denseWeight }),
      ...(usesGraph(draft) && { entry_k: entryK(draft), hops: draft.hops }),
    },
    generation: cleanModel(draft.generation),
    judge: cleanModel(draft.judge),
  };
}

function cleanModel(m: ModelRef): ModelRef {
  return m.provider === "mock" ? MOCK : { ...m, model: m.model.trim(), base_url: m.base_url?.trim() };
}

/** Empty when the run can start. */
export function problems(draft: Draft): string[] {
  const models: [string, ModelRef][] = [
    ...(usesEmbedding(draft) ? [["Embedding model", draft.embedding] as [string, ModelRef]] : []),
    ...(usesGraph(draft) ? [["Graph model", draft.extraction] as [string, ModelRef]] : []),
    ["Answer model", draft.generation],
    ["Judge model", draft.judge],
  ];
  return models.flatMap(([label, m]) => {
    if (m.provider === "mock") return [];
    const found: string[] = [];
    if (!m.model.trim()) found.push(`${label}: write the model name.`);
    if (!/^https?:\/\/\S+$/.test(m.base_url?.trim() ?? "")) {
      found.push(`${label}: the address must start with http:// or https://.`);
    }
    return found;
  });
}
