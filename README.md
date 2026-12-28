# Ragscope

**Measure your RAG instead of guessing.** Change the chunk size, the search strategy or the
model, run the same questions again, and see what really got better.

[![Watch the demo video of Ragscope, 1 min 21 s, with sound](docs/images/demo.png)](https://samihael.netlify.app/projects/ragscope-demo.mp4)

## Why

A RAG (retrieval-augmented generation) searches your documents, then gives what it found to an
LLM that writes the answer. It has many settings, and it is hard to see by eye whether a change
helped. When an answer is wrong, it is also hard to tell who failed: the search or the LLM.

Ragscope answers both questions. It runs a test set through your configuration, scores the search
and the answer separately, and gives the reason behind every score.

## Features

- **Four search modes:** sparse (BM25), dense (embeddings), hybrid and graph.
- **Five quality scores,** plus latency, tokens and cost.
- **Comparison down to the question,** with the settings that changed between the runs.
- **Works with free models** (Groq, Jina, Gemini) and any OpenAI-compatible API.
- **Mock mode** to try everything without an API key.
- **Web interface and command line** that share the same config file and reports.

## Quick start

You need [uv](https://docs.astral.sh/uv/getting-started/installation/) and
[Node.js](https://nodejs.org) 22.12 or newer. No API key and no database.

```bash
git clone https://github.com/Samiha128/RAG-EVALUATOR.git
cd RAG-EVALUATOR/backend
uv run uvicorn ragscope.api.app:app
```

In a second terminal, from the project folder:

```bash
cd frontend
npm install
npm run dev
```

Open http://localhost:5173, keep the example documents and the mock models, and start a run.

> Mock scores only show that the program works. They say nothing about real quality.

## Use real models for free

1. Copy `.env.example` to `.env`.
2. Get a key from [Groq](https://console.groq.com/keys) for the answers and the judge, and from
   [Jina](https://jina.ai/embeddings) for the embeddings. Put them in `.env`.
3. Restart the backend and choose these providers in the interface.

Keys stay in the backend. They are never written in a config or a report, and Git ignores `.env`.

Free plans have daily limits. In December 2026, Groq allows 100 requests a day for
each model. A run of the 10 example questions uses about 30 of them for the judge.

## A tour

**1. Cut the documents.** Move the sliders and see the chunks change in the text.

![Chunk size and overlap sliders next to a document with its chunks in color](docs/images/chunking.png)

**2. Read the scores.** `n/a` means that the metric does not apply. An error is never counted as 0.

![Results of a run: five average scores, latency, tokens and the score of each question](docs/images/run.png)

**3. Find out why.** For each question, see the answer, the expected answer and the chunks that the
search found. The passage needed to answer is highlighted.

![A question with its answer on the left and the retrieved chunks on the right](docs/images/question.png)

**4. Compare two runs.** See the average scores side by side, then the questions where they differ.

![Two runs compared side by side: average scores, then the questions where they differ](docs/images/compare.png)

## How it works

```mermaid
flowchart LR
    D[Documents] --> C[Chunks]
    C --> I[(Index)]
    Q[Question] --> S[Search]
    I --> S
    S --> G[LLM writes the answer]
    G --> E[Scores]
    S --> E
    T[Expected answer<br/>and needed passages] --> E
    E --> R[Report]
```

### Search modes

| Mode | How it searches | Good for |
| --- | --- | --- |
| Sparse | Same words (BM25) | Codes and exact names |
| Dense | Same meaning (embeddings) | Questions asked in other words |
| Hybrid | Both rankings merged (weighted RRF) | A mix of the two |
| Graph | Starts with dense, then follows the links between names | Answers spread over several documents |

For the graph, an LLM reads each chunk once and lists the names in it and how they are related. If
one chunk says that leave requests go through the HR portal, and another that the HR portal needs
two-factor login, the search can go from the first to the second.

### Scores

| Score | Question it answers | Who fails when it is low | Computed by |
| --- | --- | --- | --- |
| Context recall | Did the search find every passage it needed? | Search | Code |
| Context precision | Do the useful chunks come first? | Search | Code |
| Faithfulness | Is everything in the answer supported by the chunks? | LLM | Judge |
| Answer relevancy | Does the answer address the question? | LLM | Judge |
| Correctness | Does the answer match the expected one? | Either | Judge |

The two search scores compare positions in the text, so they need no LLM and never change between
two identical searches. For the others, a judge LLM gives verdicts and the code turns them into a
score.

## Example result

Dense against graph on the 10 example questions, with the same chunks (500 / 50) and top 4.
Embeddings: `jina-embeddings-v5-text-small`. Answers and graph: `gpt-oss-20b`. Judge:
`gpt-oss-120b`.

| | Dense | Graph |
| --- | --- | --- |
| Context recall | 1.00 | 1.00 |
| Context precision | 0.94 | 0.94 |
| Faithfulness | 0.92 | 0.86 |
| Answer relevancy | 0.94 | 1.00 |
| Correctness | 0.95 | 1.00 |
| Average latency | 1.2 s | 1.1 s |
| Time to build the index | 0.9 s | 92 s |

On these questions the graph finds nothing more than dense search, and its index takes much longer
to build. The other differences come from a few answers in a single run, too few to name a winner.
Graph search is meant for questions that need several documents:
[`test_set_multi_hop.json`](data/demo/test_set_multi_hop.json) has six questions to test that.

## Command line

```bash
cd backend
uv run ragscope run ../data/demo/config.mock-hybrid.json --documents ../data/demo/documents --test-set ../data/demo/test_set.json --output ../reports
```

The web interface shows every report saved in `reports/`. More configs are in
[`data/demo`](data/demo).

## Use your own data

Add `.txt` files and a test set in the first step of the interface. The needed passages must be
copied word for word from the documents:

```json
{
  "name": "my_test_set",
  "test_cases": [
    {
      "id": "q01",
      "question": "How many days of paid leave do I get?",
      "expected_answer": "22 working days per year.",
      "ground_truth_context": ["Every permanent employee gets 22 working days of paid leave per year."]
    }
  ]
}
```

Leave `ground_truth_context` empty for a question that the documents cannot answer: a good RAG says
that it does not know.

## Keep the indexes in Postgres (optional)

Without a database, indexes live in memory and are lost when the backend stops. To keep them, set
`DATABASE_URL` in `.env` to a Postgres database with the `pgvector` extension, such as a free
[Neon](https://neon.tech) one.

## Project structure

```text
backend/src/ragscope/
  config.py       one run = one config
  ingestion/      load and cut the documents
  embeddings/     text to vectors
  extraction/     text to entities and relations, for the graph
  retrieval/      the four search modes and the stores (memory, Postgres)
  generation/     the LLM that answers
  evaluation/     the scores and the report
  api/            HTTP endpoints for the web interface
  cli.py          command line
frontend/src/     React and TypeScript interface
data/demo/        example documents, questions and configs
docs/             problem and scope
```

Built with Python, FastAPI, Pydantic, Postgres with pgvector, React, TypeScript and Vite.

## Tests

```bash
cd backend
uv run --extra dev pytest

cd ../frontend
npm test
```

The Postgres tests are skipped unless the `DATABASE_URL` environment variable is set.

## Limits

- Only `.txt` documents.
- The interface has no login. Do not put it online with your keys: any visitor could use them.
- An LLM judge makes mistakes. Read the reasons, and keep the same judge when you compare runs.
- Ten questions show big differences, not small ones.


