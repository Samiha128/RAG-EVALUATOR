"""The JSON shapes that only the API needs. The others already exist: RunConfig, EvalReport..."""

from typing import Literal

from pydantic import BaseModel, Field

from ..config import RunConfig
from ..evaluation import EvalReport
from ..ingestion import Document
from ..testset import EvalSet


class Dataset(BaseModel):
    documents: list[Document] = Field(min_length=1)
    test_set: EvalSet


class NewRun(Dataset):
    config: RunConfig


class Run(BaseModel):
    id: str
    name: str
    status: Literal["running", "done", "failed"]
    progress: str = ""  # while running, e.g. "answering 4/10"
    error: str | None = None  # when failed
    report: EvalReport | None = None  # when done
