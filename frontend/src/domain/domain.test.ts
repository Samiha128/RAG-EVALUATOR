import { describe, expect, test } from "vitest";
import type { EvalReport } from "../api/types";
import { changedSettings, differences, winners } from "./compare";
import { casesWithMissingContext, normalizeText, parseTestSet } from "./dataset";
import type { Draft } from "./draft";
import { INITIAL_DRAFT, problems, toRunConfig, withChunkSize } from "./draft";
import { describeProgress, formatCost, formatSeconds } from "./format";
import { markPassages } from "./highlight";
import { defaultModel, PROVIDERS, providerIdOf, providersFor } from "./providers";

const openai = { provider: "openai_compatible", base_url: "https://a.test/v1", model: "m" } as const;

describe("config", () => {
  test("sparse has no embedding and only hybrid has a weight", () => {
    const sparse = toRunConfig({ ...INITIAL_DRAFT, mode: "sparse", embedding: openai });
    expect(sparse.embedding).toBeUndefined();
    expect(sparse.retrieval).toEqual({ mode: "sparse", top_k: 4 });
    expect(toRunConfig(INITIAL_DRAFT).retrieval.dense_weight).toBe(0.5);
  });

  test("only graph has an extraction model, and it never starts from more than top k", () => {
    const graph = toRunConfig({ ...INITIAL_DRAFT, mode: "graph", topK: 1, extraction: openai });
    expect(graph.extraction).toEqual(openai);
    expect(graph.embedding).toBeDefined();
    expect(graph.retrieval).toEqual({ mode: "graph", top_k: 1, entry_k: 1, hops: 1 });
    expect(toRunConfig({ ...INITIAL_DRAFT, extraction: openai }).extraction).toBeUndefined();
  });

  test("a smaller chunk size pulls the overlap down with it", () => {
    expect(withChunkSize({ size: 500, overlap: 300 }, 200)).toEqual({ size: 200, overlap: 199 });
  });

  test("a hidden embedding model is not a problem in sparse mode", () => {
    const draft = { ...INITIAL_DRAFT, embedding: { ...openai, model: " " } };
    expect(problems(draft)).toHaveLength(1);
    expect(problems({ ...draft, mode: "sparse" })).toEqual([]);
  });
});

describe("dataset", () => {
  test("Windows line endings are read as Python reads them", () => {
    expect(normalizeText("\uFEFFa\r\nb")).toBe("a\nb");
  });

  test.each([
    ["{", "not valid JSON"],
    ["null", "test_cases"],
    ['{"name":"x","test_cases":[null]}', 'Question 1 has no "id"'],
    ['{"name":"x","test_cases":[{"id":"1","question":"q"}]}', 'no "expected_answer"'],
  ])("explains what is wrong in %s", (json, message) => {
    expect(() => parseTestSet(json)).toThrow(message);
  });

  test("finds questions whose passage is not in the documents", () => {
    const testSet = {
      name: "t",
      test_cases: [
        { id: "a", question: "?", expected_answer: ".", ground_truth_context: ["Two days."] },
        { id: "b", question: "?", expected_answer: ".", ground_truth_context: [] },
      ],
    };
    const documents = [{ source: "x.txt", text: "It takes two days." }];
    expect(casesWithMissingContext({ documents, testSet }).map((c) => c.id)).toEqual(["a"]);
    documents[0]!.text = "Two days. Maybe.";
    expect(casesWithMissingContext({ documents, testSet })).toEqual([]);
  });
});

describe("compare", () => {
  const report = (change: Partial<Draft>, scores: Record<string, number | null>): EvalReport => ({
    config: toRunConfig({ ...INITIAL_DRAFT, ...change }),
    test_set: "t",
    created_at: "",
    index: { chunks: 1 },
    summary: {},
    performance: null,
    results: Object.entries(scores).map(([id, score]) => ({
      case: { id, question: id, expected_answer: "", ground_truth_context: [] },
      answer: null,
      error: null,
      metrics: [{ name: "context_recall", score, reason: "", error: null }],
    })),
  });

  test("finds the questions that differ, among those every run answered", () => {
    const a = report({}, { q1: 1, q2: 1, q3: 0 });
    const b = report({}, { q1: 1, q2: null });
    expect(differences([a, b])).toEqual([
      { caseId: "q2", question: "q2", metric: "context_recall", scores: [1, null] },
    ]);
  });

  test("names what changes, without settings that a run does not use", () => {
    const names = (...drafts: Partial<Draft>[]) =>
      changedSettings(drafts.map((d) => report(d, {}).config));
    expect(names({ mode: "sparse" }, { mode: "hybrid" })).toEqual(["retrieval mode"]);
    expect(names({}, { denseWeight: 0.7, topK: 8 })).toEqual(["top k", "dense weight"]);
    expect(names({ mode: "dense" }, { mode: "dense", denseWeight: 0.7 })).toEqual([]);
    expect(names({ mode: "graph" }, { mode: "graph", hops: 2 })).toEqual(["hops"]);
    expect(names({ mode: "dense" }, { mode: "graph", hops: 2 })).toEqual(["retrieval mode"]);
  });

  test("nobody wins when the numbers shown are equal", () => {
    expect(winners([0.8, 0.76, null])).toEqual([true, false, false]);
    expect(winners([0.801, 0.799])).toEqual([false, false]);
    expect(winners([0.9, 0.9, 0.5])).toEqual([true, true, false]);
  });
});

test("passages are highlighted, even next to each other", () => {
  expect(markPassages("abcd", ["b", "c"])).toEqual([
    { text: "a", marked: false },
    { text: "bc", marked: true },
    { text: "d", marked: false },
  ]);
});

test("an unknown cost is never shown as 0", () => {
  expect(formatCost(null)).toBe("unknown");
  expect(formatCost(0.00001)).toBe("< $0.0001");
  expect(formatSeconds(0.25)).toBe("250 ms");
});

test("reads the progress sent by the backend", () => {
  expect(describeProgress("answering 4/10")).toEqual({
    text: "Answering question 4 of 10",
    share: 0.4,
  });
  expect(describeProgress("extracting 3/12").share).toBe(0.25);
  expect(describeProgress("indexing").share).toBeNull();
  expect(describeProgress("something new").share).toBeNull();
});

describe("providers", () => {
  test("every proposed provider gives a model that is ready to run", () => {
    for (const role of ["embedding", "extraction", "generation", "judge"] as const) {
      for (const { id } of providersFor(role)) {
        const model = defaultModel(id, role);
        expect(providerIdOf(model, role)).toBe(id);
        expect(problems({ ...INITIAL_DRAFT, mode: "graph", [role]: model })).toEqual([]);
      }
    }
    expect(new Set(PROVIDERS.map((p) => p.key)).size).toBe(PROVIDERS.length);
  });

  test("only the graph model thinks less, so the answers stay comparable", () => {
    expect(defaultModel("groq", "extraction").reasoning_effort).toBe("low");
    expect(defaultModel("groq", "generation")).not.toHaveProperty("reasoning_effort");
  });

  test("Groq has no embedding model", () => {
    expect(providersFor("embedding").map((p) => p.id)).toEqual(["jina", "gemini", "openai"]);
  });
});
