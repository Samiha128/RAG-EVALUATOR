"""Ingestion data models: plain data, no I/O."""
from pydantic import BaseModel, Field


class Document(BaseModel):
    text: str
    source: str  # file name: lets us show where a retrieved chunk came from


class Chunk(BaseModel):
    id: str  # deterministic: same input + config => same id (reproducible runs)
    text: str
    source: str
    index: int = Field(ge=0)
    start: int  # char offsets in the original document, for debugging/trace
    end: int
