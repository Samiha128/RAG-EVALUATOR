import { useEffect, useRef, useState } from "react";
import { Link, Navigate, useNavigate, useParams } from "react-router";
import { api } from "../api";
import type { Chunk, Dataset, Mode, Run, RunConfig, TextDocument } from "../api/types";
import { ChunkPreview } from "../components/ChunkPreview";
import { ModelField } from "../components/ModelField";
import { Slider } from "../components/Slider";
import { casesWithMissingContext, normalizeText, parseTestSet } from "../domain/dataset";
import type { Draft } from "../domain/draft";
import {
  defaultName,
  entryK,
  problems,
  toRunConfig,
  usesEmbedding,
  usesGraph,
  withChunkSize,
} from "../domain/draft";
import { MODE_LABEL } from "../domain/format";

const STEPS = ["documents", "chunking", "retrieval", "models", "review"] as const;
type Step = (typeof STEPS)[number];

const STEP_LABEL: Record<Step, string> = {
  documents: "Documents",
  chunking: "Chunking",
  retrieval: "Retrieval",
  models: "Models",
  review: "Review and run",
};

const MODES: { mode: Mode; help: string }[] = [
  { mode: "sparse", help: "Same words (BM25). Good for codes and exact names. No embedding." },
  { mode: "dense", help: "Same meaning (embeddings). Finds the idea in other words." },
  { mode: "hybrid", help: "Both, merged into one ranking." },
  {
    mode: "graph",
    help: "Starts with dense, then follows the links between names (teams, tools…). For questions that need several documents.",
  },
];

interface Props {
  draft: Draft;
  setDraft: (draft: Draft) => void;
  dataset: Dataset;
  setDataset: (dataset: Dataset) => void;
  startRun: (config: RunConfig, dataset: Dataset) => Promise<Run>;
}

export function NewRunPage(props: Props) {
  const { draft, dataset } = props;
  const step = STEPS.find((s) => s === useParams().step);
  if (!step) return <Navigate to="/new/documents" replace />;

  const index = STEPS.indexOf(step);
  const previous = STEPS[index - 1];
  const next = STEPS[index + 1];
  const summary: Record<Step, string> = {
    documents: `${dataset.documents.length} files, ${dataset.testSet.test_cases.length} questions`,
    chunking: `Recursive, ${draft.chunking.size} / ${draft.chunking.overlap}`,
    retrieval: `${MODE_LABEL[draft.mode]}, top ${draft.topK}`,
    models: draft.generation.model || "To choose",
    review: "Check, then start",
  };

  return (
    <main className={`wizard ${step === "chunking" ? "with-preview" : ""}`}>
      <nav className="steps" aria-label="Steps">
        {STEPS.map((s, i) => (
          <Link
            key={s}
            to={`/new/${s}`}
            className={i < index ? "done" : ""}
            aria-current={s === step ? "step" : undefined}
          >
            {STEP_LABEL[s]}
            <span>{summary[s]}</span>
          </Link>
        ))}
      </nav>
      {step === "documents" && <DocumentsStep {...props} />}
      {step === "chunking" && <ChunkingStep {...props} />}
      {step === "retrieval" && <RetrievalStep {...props} />}
      {step === "models" && <ModelsStep {...props} />}
      {step === "review" && <ReviewStep {...props} />}
      <div className="wizard-foot">
        {previous ? (
          <Link className="button" to={`/new/${previous}`}>
            Back
          </Link>
        ) : (
          <span />
        )}
        {next && (
          <Link className="button primary" to={`/new/${next}`}>
            Next: {STEP_LABEL[next]}
          </Link>
        )}
      </div>
    </main>
  );
}

function DocumentsStep({ dataset, setDataset }: Props) {
  const [error, setError] = useState<string | null>(null);
  const { documents, testSet } = dataset;
  const missing = casesWithMissingContext(dataset);

  const load = async (change: () => Promise<Dataset>) => {
    try {
      setDataset(await change());
      setError(null);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  };

  const addDocuments = (files: File[]) =>
    load(async () => {
      const added = await Promise.all(files.map(readDocument));
      const names = new Set(added.map((d) => d.source));
      return { ...dataset, documents: [...documents.filter((d) => !names.has(d.source)), ...added] };
    });

  return (
    <section className="form wide">
      <h1>Documents and questions</h1>
      <p className="muted">The RAG searches in the documents. The questions are the exam.</p>
      {error && (
        <p className="notice bad" role="alert">
          {error}
        </p>
      )}

      <div className="section-head">
        <h2>Documents</h2>
        <FileButton label="Add .txt files" accept=".txt" multiple onFiles={addDocuments} />
      </div>
      <ul className="files">
        {documents.map((d) => (
          <li key={d.source}>
            <span>{d.source}</span>
            <span className="muted">{d.text.length.toLocaleString("en")} characters</span>
            <button
              type="button"
              className="link"
              disabled={documents.length === 1}
              aria-label={`Remove ${d.source}`}
              onClick={() =>
                setDataset({ ...dataset, documents: documents.filter((x) => x !== d) })
              }
            >
              Remove
            </button>
          </li>
        ))}
      </ul>

      <div className="section-head">
        <h2>
          Questions: {testSet.name} ({testSet.test_cases.length})
        </h2>
        <FileButton
          label="Replace with a .json file"
          accept=".json"
          onFiles={([file]) =>
            load(async () => ({ ...dataset, testSet: parseTestSet(await file!.text()) }))
          }
        />
      </div>
      {missing.length > 0 && <MissingContext ids={missing.map((c) => c.id)} />}
      <div className="scroll">
        <table>
          <thead>
            <tr>
              <th>Question</th>
              <th>Expected answer</th>
            </tr>
          </thead>
          <tbody>
            {testSet.test_cases.map((c) => (
              <tr key={c.id}>
                <td>{c.question}</td>
                <td>{c.expected_answer}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}

async function readDocument(file: File): Promise<TextDocument> {
  if (!file.name.toLowerCase().endsWith(".txt")) {
    throw new Error(`${file.name}: only .txt files are accepted for now.`);
  }
  const text = normalizeText(await file.text());
  if (!text.trim()) throw new Error(`${file.name} is empty.`);
  return { source: file.name, text };
}

function MissingContext({ ids }: { ids: string[] }) {
  return (
    <p className="notice bad" role="alert">
      The needed passage of these questions is not in the documents, word for word: {ids.join(", ")}
      . The run cannot start until this is fixed.
    </p>
  );
}

interface FileButtonProps {
  label: string;
  accept: string;
  multiple?: boolean;
  onFiles: (files: File[]) => void;
}

function FileButton({ label, accept, multiple, onFiles }: FileButtonProps) {
  return (
    <label className="button small">
      {label}
      <input
        type="file"
        className="visually-hidden"
        accept={accept}
        multiple={multiple}
        onChange={(e) => {
          const files = [...(e.target.files ?? [])];
          e.target.value = ""; // so choosing the same file again works
          if (files.length) onFiles(files);
        }}
      />
    </label>
  );
}

function ChunkingStep({ draft, setDraft, dataset }: Props) {
  const { chunking } = draft;
  const { documents } = dataset;
  const [shown, setShown] = useState(documents[1]?.source ?? documents[0]!.source);
  const [chunks, setChunks] = useState<Chunk[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const document = documents.find((d) => d.source === shown) ?? documents[0]!;

  useEffect(() => {
    // Wait until the slider rests, and drop the old request: its answer must not
    // replace a newer one.
    const old = new AbortController();
    const timer = setTimeout(async () => {
      try {
        setChunks(await api.previewChunks(documents, chunking, old.signal));
        setError(null);
      } catch (e) {
        if (!old.signal.aborted) setError(e instanceof Error ? e.message : String(e));
      }
    }, 150);
    return () => {
      clearTimeout(timer);
      old.abort();
    };
  }, [documents, chunking]);

  return (
    <>
      <section className="form">
        <h1>Cut the documents</h1>
        <p className="muted">Change the values and see the chunks move in the text.</p>
        <Slider
          label="Chunk size"
          help="Characters at most. Bigger keeps more context, smaller is more precise."
          value={chunking.size}
          min={100}
          max={2000}
          onChange={(size) => setDraft({ ...draft, chunking: withChunkSize(chunking, size) })}
        />
        <Slider
          label="Overlap"
          help="Characters at most repeated between two chunks. Only whole sentences or paragraphs are repeated, so a small overlap can repeat nothing."
          value={chunking.overlap}
          min={0}
          max={Math.min(500, chunking.size - 1)}
          onChange={(overlap) => setDraft({ ...draft, chunking: { ...chunking, overlap } })}
        />
        {error && (
          <p className="notice bad" role="alert">
            {error}
          </p>
        )}
        <div className="result" aria-live="polite">
          <strong>
            {chunks ? `${chunks.length} chunks from ${documents.length} documents` : "Cutting…"}
          </strong>
          <p className="muted">Changing these values rebuilds the index.</p>
        </div>
      </section>
      <section className="preview">
        <div className="section-head">
          <select
            aria-label="Document shown"
            value={document.source}
            onChange={(e) => setShown(e.target.value)}
          >
            {documents.map((d) => (
              <option key={d.source}>{d.source}</option>
            ))}
          </select>
          <span className="overlap key">Overlap</span>
        </div>
        <ChunkPreview
          document={document}
          chunks={(chunks ?? []).filter((c) => c.source === document.source)}
        />
      </section>
    </>
  );
}

function RetrievalStep({ draft, setDraft }: Props) {
  return (
    <section className="form">
      <h1>Find the right chunks</h1>
      <fieldset className="field">
        <legend>Search mode</legend>
        <div className="choices">
          {MODES.map(({ mode, help }) => (
            <label key={mode} className="choice">
              <input
                type="radio"
                name="mode"
                checked={draft.mode === mode}
                onChange={() => setDraft({ ...draft, mode })}
              />
              <span>
                <strong>{MODE_LABEL[mode]}</strong>
                <span className="muted">{help}</span>
              </span>
            </label>
          ))}
        </div>
      </fieldset>
      {draft.mode === "hybrid" && (
        <Slider
          label="Dense weight"
          help={`Meaning counts for ${percent(draft.denseWeight)}, words for ${percent(1 - draft.denseWeight)}.`}
          value={draft.denseWeight}
          min={0}
          max={1}
          step={0.05}
          onChange={(denseWeight) => setDraft({ ...draft, denseWeight })}
        />
      )}
      <Slider
        label="Top k"
        help="Chunks given to the answer model. More finds more, but costs more and adds noise."
        value={draft.topK}
        min={1}
        max={20}
        onChange={(topK) => setDraft({ ...draft, topK })}
      />
      {usesGraph(draft) && (
        <>
          <Slider
            label="Entry chunks"
            help="Chunks found by dense search. The graph starts from them and fills the other places."
            value={entryK(draft)}
            min={1}
            max={draft.topK}
            onChange={(value) => setDraft({ ...draft, entryK: value })}
          />
          <Slider
            label="Hops"
            help="Relations to follow. 0: only chunks with the same names. More goes further, but adds noise."
            value={draft.hops}
            min={0}
            max={3}
            onChange={(hops) => setDraft({ ...draft, hops })}
          />
        </>
      )}
      {usesEmbedding(draft) && (
        <ModelField
          label="Embedding model"
          help="Turns text into vectors. Changing it rebuilds the index."
          role="embedding"
          value={draft.embedding}
          onChange={(embedding) => setDraft({ ...draft, embedding })}
        />
      )}
      {usesGraph(draft) && (
        <ModelField
          label="Graph model"
          help="Reads each chunk once to find the names and their relations: one request per chunk. Changing it rebuilds the index."
          role="extraction"
          value={draft.extraction}
          onChange={(extraction) => setDraft({ ...draft, extraction })}
        />
      )}
    </section>
  );
}

const percent = (share: number) => `${Math.round(share * 100)}%`;

function ModelsStep({ draft, setDraft }: Props) {
  return (
    <section className="form">
      <h1>Choose the models</h1>
      <ModelField
        label="Answer model"
        help="Reads the chunks and writes the answer."
        role="generation"
        value={draft.generation}
        onChange={(generation) => setDraft({ ...draft, generation })}
      />
      <ModelField
        label="Judge model"
        help="Scores the answers. Keep the same judge when you compare runs."
        role="judge"
        value={draft.judge}
        onChange={(judge) => setDraft({ ...draft, judge })}
      />
      <p className="muted">
        API keys are not asked here. They stay in the backend, in the .env file.
      </p>
    </section>
  );
}

function ReviewStep({ draft, setDraft, dataset, startRun }: Props) {
  const navigate = useNavigate();
  const [state, setState] = useState<"ready" | "starting">("ready");
  const [error, setError] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);
  const running = useRef(false); // blocks a double click before React updates the button
  const config = toRunConfig(draft);
  const json = JSON.stringify(config, null, 2);
  const missing = casesWithMissingContext(dataset);
  const found = problems(draft);

  const run = async () => {
    if (running.current) return;
    running.current = true;
    setState("starting");
    setError(null);
    try {
      const { id } = await startRun(config, dataset);
      navigate(`/runs/${id}`);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
      setState("ready");
    } finally {
      running.current = false;
    }
  };

  const copy = async () => {
    try {
      await navigator.clipboard.writeText(json);
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    } catch {
      setError("The browser did not allow copying. Select the text and copy it yourself.");
    }
  };

  return (
    <section className="form wide">
      <h1>Review and run</h1>
      <label className="field">
        Run name
        <input
          value={draft.name}
          placeholder={defaultName(draft)}
          onChange={(e) => setDraft({ ...draft, name: e.target.value })}
        />
      </label>
      {missing.length > 0 && <MissingContext ids={missing.map((c) => c.id)} />}
      {found.map((problem) => (
        <p key={problem} className="notice bad" role="alert">
          {problem}
        </p>
      ))}
      {error && (
        <p className="notice bad" role="alert">
          {error}
        </p>
      )}
      <div className="section-head">
        <h2>Config</h2>
        <button type="button" className="button small" onClick={copy}>
          {copied ? "Copied" : "Copy"}
        </button>
      </div>
      <pre>{json}</pre>
      <p className="muted">
        This is the same config file as the command line: save it as .json and use it with{" "}
        <code>ragscope run</code>.
      </p>
      <button
        type="button"
        className="button primary run"
        disabled={state === "starting" || missing.length > 0 || found.length > 0}
        onClick={run}
      >
        {state === "starting"
          ? "Starting…"
          : `Run ${dataset.testSet.test_cases.length} questions`}
      </button>
    </section>
  );
}
