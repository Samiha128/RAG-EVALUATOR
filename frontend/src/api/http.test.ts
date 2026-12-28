import { afterEach, expect, test, vi } from "vitest";
import { HttpApi } from "./http";

const api = new HttpApi();

function answer(body: string, status = 200) {
  const fetch = vi.fn(async (_path: string, _init?: RequestInit) => new Response(body, { status }));
  vi.stubGlobal("fetch", fetch);
  return fetch;
}

afterEach(() => vi.unstubAllGlobals());

test("sends the names that the backend expects", async () => {
  const fetch = answer('{"id":"1","name":"n","status":"running","progress":""}');
  const model = { provider: "mock", model: "mock" } as const;
  const config = {
    name: "n",
    chunking: { size: 5, overlap: 0 },
    retrieval: { mode: "sparse", top_k: 1 },
    generation: model,
    judge: model,
  } as const;
  const testSet = { name: "t", test_cases: [] };
  await api.startRun(config, { documents: [], testSet });
  const [path, init] = fetch.mock.calls[0]!;
  expect(path).toBe("/api/runs");
  expect(JSON.parse(init!.body as string)).toEqual({ config, documents: [], test_set: testSet });
});

test("explains which field is wrong", async () => {
  answer('{"detail":[{"loc":["body","chunking"],"msg":"overlap too big"}]}', 422);
  await expect(api.listRuns()).rejects.toMatchObject({
    message: "chunking: overlap too big",
    status: 422,
  });
});

test("keeps the 404, so a lost run can be recognised", async () => {
  answer('{"detail":"This run does not exist."}', 404);
  await expect(api.getRun("x")).rejects.toMatchObject({ status: 404 });
});

test("says when the backend is off: the proxy answers without JSON", async () => {
  answer("", 500);
  await expect(api.listRuns()).rejects.toThrow("The backend does not answer");
});
