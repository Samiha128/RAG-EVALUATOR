"""RunConfig: the single contract between UI, CLI and API.

Rules:
- Everything that should be *compared* between experiments lives here.
- Operational knobs (batch size, retries, timeouts) do NOT: they stay inside adapters.
- Secrets (API keys) never live here: `extra="forbid"` rejects an `api_key` field,
  keys come from environment variables.
- Fields are split into BUILD-time (change => rebuild the index) and QUERY-time
  (change => reuse the index). `index_fingerprint()` encodes that split.
"""

import hashlib
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .ingestion.chunker import ChunkConfig

MetricName = Literal[
    "faithfulness", "answer_relevancy", "context_precision", "context_recall", "correctness"
]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ModelRef(_Strict):
    """Any OpenAI-compatible endpoint: OpenAI, Ollama, OpenRouter, vLLM..."""

    provider: Literal["openai_compatible"] = "openai_compatible"
    base_url: str = "https://api.openai.com/v1"
    model: str

    @model_validator(mode="after")
    def _check_url(self):
        if not self.base_url.startswith(("http://", "https://")):
            raise ValueError("base_url must start with http:// or https://")
        if not self.model.strip():
            raise ValueError("model must not be empty")
        return self


class EmbeddingConfig(ModelRef):
    model: str = "text-embedding-3-small"
    dimensions: int | None = Field(default=None, gt=0)  # None = model default


class DenseRetrieval(_Strict):
    mode: Literal["dense"] = "dense"
    top_k: int = Field(default=4, gt=0)


class SparseRetrieval(_Strict):
    mode: Literal["sparse"] = "sparse"
    top_k: int = Field(default=4, gt=0)


class HybridRetrieval(_Strict):
    mode: Literal["hybrid"] = "hybrid"
    top_k: int = Field(default=4, gt=0)
    fusion: Literal["rrf"] = "rrf"
    dense_weight: float = Field(default=0.5, ge=0.0, le=1.0)  # sparse weight = 1 - this


# `mode` is the discriminator: each mode only accepts its own fields.
Retrieval = Annotated[
    DenseRetrieval | SparseRetrieval | HybridRetrieval, Field(discriminator="mode")
]


class GenerationConfig(ModelRef):
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    system_prompt: str = "Answer using only the provided context. If unsure, say you don't know."


class JudgeConfig(ModelRef):
    """Keep the judge fixed when comparing runs, otherwise score differences may
    come from the judge and not from the RAG."""

    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    metrics: list[MetricName] = Field(
        default_factory=lambda: [
            "faithfulness",
            "answer_relevancy",
            "context_recall",
            "correctness",
        ],
        min_length=1,
    )


class RunConfig(_Strict):
    name: str = "run"
    chunking: ChunkConfig = Field(default_factory=ChunkConfig)
    embedding: EmbeddingConfig | None = None  # not needed for sparse-only retrieval
    retrieval: Retrieval = Field(default_factory=DenseRetrieval)
    generation: GenerationConfig
    judge: JudgeConfig

    @model_validator(mode="after")
    def _embedding_rules(self):
        needs = self.retrieval.mode in ("dense", "hybrid")
        if needs and self.embedding is None:
            self.embedding = EmbeddingConfig()  # sensible default, explicit in snapshot
        if not needs and self.embedding is not None:
            raise ValueError("embedding is not used when retrieval.mode is 'sparse'")
        return self

    def build_config(self) -> dict:
        """Everything that decides what the index contains."""
        return {
            "chunking": self.chunking.model_dump(),
            "embedding": self.embedding.model_dump() if self.embedding else None,
            "mode": self.retrieval.mode,
        }

    def index_fingerprint(self) -> str:
        """Same fingerprint => same index can be reused (top_k, generation, judge
        changes do not trigger a rebuild)."""
        import json

        blob = json.dumps(self.build_config(), sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()[:16]

    def snapshot(self) -> str:
        """Full JSON stored with every run so it stays reproducible."""
        return self.model_dump_json(indent=2)
