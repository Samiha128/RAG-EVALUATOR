import type { ModelRef } from "../api/types";

export type Role = "embedding" | "extraction" | "generation" | "judge";

interface Offer {
  /** The first one is chosen by default. Any other model name can be typed. */
  models: string[];
  /** Requests per minute, a little under the limit of the free plan. */
  pace?: number;
  /** Reasoning models think less, and use fewer tokens of the free plan. */
  effort?: "low";
}

export interface Provider {
  id: string;
  label: string;
  base_url: string;
  /** The variable that the backend reads. The key itself never comes here. */
  key: string;
  keyUrl: string;
  note?: string;
  offers: Partial<Record<Role, Offer>>;
}

// Model names and free limits checked on 28 December 2026. Providers change them often.
export const PROVIDERS: Provider[] = [
  {
    id: "groq",
    label: "Groq (free plan)",
    base_url: "https://api.groq.com/openai/v1",
    key: "GROQ_API_KEY",
    keyUrl: "https://console.groq.com/keys",
    note: "Free plan: 100 requests a day for each model. The judge needs about 30 for the 10 demo questions.",
    offers: {
      extraction: { models: ["openai/gpt-oss-20b", "openai/gpt-oss-120b"], pace: 8, effort: "low" },
      generation: { models: ["openai/gpt-oss-20b", "openai/gpt-oss-120b"], pace: 8 },
      judge: { models: ["openai/gpt-oss-120b", "openai/gpt-oss-20b"], pace: 6 },
    },
  },
  {
    id: "jina",
    label: "Jina (free tokens)",
    base_url: "https://api.jina.ai/v1",
    key: "JINA_API_KEY",
    keyUrl: "https://jina.ai/embeddings",
    note: "A new key has 10 million free tokens, for non-commercial use.",
    offers: {
      embedding: { models: ["jina-embeddings-v5-text-small", "jina-embeddings-v5-text-nano"], pace: 60 },
    },
  },
  {
    id: "gemini",
    label: "Google Gemini (free plan)",
    base_url: "https://generativelanguage.googleapis.com/v1beta/openai",
    key: "GEMINI_API_KEY",
    keyUrl: "https://aistudio.google.com/apikey",
    note: "On the free plan, Google can use your texts to improve its products: no private documents.",
    offers: {
      // Not gemini-embedding-2: it is made for mixed media, this one for text.
      embedding: { models: ["gemini-embedding-001"], pace: 60 },
      extraction: { models: ["gemini-3.5-flash-lite"], pace: 8 },
      generation: { models: ["gemini-3.5-flash-lite"], pace: 8 },
      judge: { models: ["gemini-3.5-flash-lite"], pace: 8 },
    },
  },
  {
    id: "openai",
    label: "OpenAI (paid)",
    base_url: "https://api.openai.com/v1",
    key: "OPENAI_API_KEY",
    keyUrl: "https://platform.openai.com/api-keys",
    offers: {
      embedding: { models: ["text-embedding-3-small"] },
      extraction: { models: ["gpt-6-luna"] },
      generation: { models: ["gpt-6-luna"] },
      judge: { models: ["gpt-6.1-terra"] },
    },
  },
];

export const providersFor = (role: Role) => PROVIDERS.filter((p) => p.offers[role]);

/** "mock", the id of a known provider, or "other". */
export function providerIdOf(value: ModelRef, role: Role): string {
  if (value.provider === "mock") return "mock";
  return providersFor(role).find((p) => p.base_url === value.base_url)?.id ?? "other";
}

/** The model to start with when the user chooses a provider. */
export function defaultModel(id: string, role: Role): ModelRef {
  if (id === "mock") return { provider: "mock", model: "mock" };
  const provider = PROVIDERS.find((p) => p.id === id);
  const offer = provider?.offers[role];
  return {
    provider: "openai_compatible",
    base_url: provider?.base_url ?? "",
    model: offer?.models[0] ?? "",
    requests_per_minute: offer?.pace,
    ...(offer?.effort && { reasoning_effort: offer.effort }),
  };
}
