"""The HTTP door to ragscope. Like the CLI, it only translates: it receives a request,
calls the code that already exists, and returns the result. No calculation here.

    uv run uvicorn ragscope.api.app:app --reload
"""

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from dotenv import find_dotenv, load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi import Path as UrlPart

from ..ingestion import Chunk, ChunkConfig, Document, chunk_document, load_txt
from ..testset import load_test_set
from .jobs import Jobs
from .schemas import Dataset, NewRun, Run
from .store import ReportStore

ROOT = Path(__file__).parents[4]
DEMO = ROOT / "data" / "demo"

jobs = Jobs(ReportStore(ROOT / "reports"))


@asynccontextmanager
async def lifespan(_: FastAPI):
    load_dotenv(find_dotenv(usecwd=True))  # the API keys, when the server starts
    yield


app = FastAPI(title="Ragscope", lifespan=lifespan)


# --- New run page ---


@app.get("/api/demo-dataset")
def demo_dataset() -> Dataset:
    return Dataset(
        documents=[load_txt(p) for p in sorted((DEMO / "documents").glob("*.txt"))],
        test_set=load_test_set(DEMO / "test_set.json"),
    )


@app.post("/api/chunks/preview")
def preview_chunks(documents: list[Document], chunking: ChunkConfig) -> list[Chunk]:
    return [chunk for doc in documents for chunk in chunk_document(doc, chunking)]


# --- Runs ---


@app.post("/api/runs", status_code=202)  # 202: accepted, but not finished
def start_run(new: NewRun) -> Run:
    return jobs.start(new)


@app.get("/api/runs")
def list_runs() -> list[Run]:
    return jobs.list_all()


# The id becomes a file name, so the pattern refuses things like "..\\secret".
@app.get("/api/runs/{run_id}")
def get_run(run_id: Annotated[str, UrlPart(pattern=r"^[A-Za-z0-9_-]+$")]) -> Run:
    run = jobs.get(run_id)
    if run is None:
        raise HTTPException(404, "This run does not exist.")
    return run
