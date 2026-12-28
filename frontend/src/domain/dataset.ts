import type { Dataset, EvalCase, TestSet } from "../api/types";

/** Windows files use \r\n. Python reads them as \n, so offsets must be counted the same way. */
export function normalizeText(text: string): string {
  return text.replace(/^\uFEFF/, "").replace(/\r\n?/g, "\n");
}

/** Reads a test set file, or throws an error the user can act on. */
export function parseTestSet(json: string): TestSet {
  let data: unknown;
  try {
    data = JSON.parse(json);
  } catch {
    throw new Error("This file is not valid JSON.");
  }
  const { name, test_cases: cases } = (data ?? {}) as Partial<TestSet>;
  if (typeof name !== "string" || !Array.isArray(cases) || cases.length === 0) {
    throw new Error('The file needs a "name" and at least one question in "test_cases".');
  }
  const ids = new Set<string>();
  cases.forEach((item: Partial<EvalCase> | null, i) => {
    for (const field of ["id", "question", "expected_answer"] as const) {
      if (typeof item?.[field] !== "string" || !item[field]) {
        throw new Error(`Question ${i + 1} has no "${field}".`);
      }
    }
    const context = item!.ground_truth_context ?? [];
    if (!Array.isArray(context) || context.some((s) => typeof s !== "string")) {
      throw new Error(`Question ${i + 1}: "ground_truth_context" must be a list of sentences.`);
    }
    if (ids.has(item!.id!)) throw new Error(`Two questions have the id "${item!.id}".`);
    ids.add(item!.id!);
  });
  return {
    name,
    test_cases: cases.map((c) => ({ ...c, ground_truth_context: c.ground_truth_context ?? [] })),
  };
}

/**
 * Questions whose ground truth is not in the documents, word for word. The backend
 * refuses to run them, so the user must know before starting.
 */
export function casesWithMissingContext({ documents, testSet }: Dataset): EvalCase[] {
  return testSet.test_cases.filter((c) =>
    c.ground_truth_context.some((s) => !documents.some((d) => d.text.includes(s))),
  );
}
