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


# None = do not send it. Reasoning models such as OpenAI's GPT-5 family reject any custom temperature.
# Use 0 when the model allows it, to make runs more repeatable.
Temperature = Annotated[float | None, Field(ge=0.0, le=2.0)]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ModelRef(_Strict):
    """Any OpenAI-compatible endpoint: OpenAI, Ollama, OpenRouter, vLLM..."""

    # "mock" needs no key and no network: to try the program, not to measure quality.
    provider: Literal["openai_compatible", "mock"] = "openai_compatible"
    base_url: str = "https://api.openai.com/v1"
    model: str
    # For free plans: wait between requests instead of being refused. None = no limit.
    requests_per_minute: int | None = Field(default=None, gt=0)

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


class GraphRetrieval(_Strict):
    """Starts from the chunks closest to the question, then follows the links between
    the entities they mention to reach chunks that dense search would miss."""

    mode: Literal["graph"] = "graph"
    top_k: int = Field(default=4, gt=0)
    entry_k: int = Field(default=2, gt=0)  # chunks found by dense search, where we start
    # Relations to follow. 0 = only chunks that mention the same entity as an entry chunk.
    hops: int = Field(default=1, ge=0, le=3)

    @model_validator(mode="after")
    def _check_entry(self):
        if self.entry_k > self.top_k:
            raise ValueError("entry_k must be <= top_k")
        return self


# `mode` is the discriminator: each mode only accepts its own fields.
Retrieval = Annotated[
    DenseRetrieval | SparseRetrieval | HybridRetrieval | GraphRetrieval, Field(discriminator="mode")
]


class ChatModelRef(ModelRef):
    """None = not sent, so the provider uses its own default."""

    temperature: Temperature = None
    # Reasoning models spend these tokens on thinking too, not only on the answer.
    max_output_tokens: int | None = Field(default=None, gt=0)
    reasoning_effort: Literal["low", "medium", "high"] | None = None


class ExtractionConfig(ChatModelRef):
    """The LLM that finds the entities and relations of each chunk, to build the graph."""

    # A list of relations is long: the default of some providers (Groq: 1024) cuts it.
    max_output_tokens: int | None = Field(default=4096, gt=0)


class GenerationConfig(ChatModelRef):
    system_prompt: str = "Answer using only the provided context. If unsure, say you don't know."


class JudgeConfig(ChatModelRef):
    """Keep the judge fixed when comparing runs, otherwise score differences may
    come from the judge and not from the RAG."""

    metrics: list[MetricName] = Field(
        default_factory=lambda: [
            "faithfulness",
            "answer_relevancy",
            "context_precision",
            "context_recall",
            "correctness",
        ],
        min_length=1,
    )


class Price(_Strict):
    """US dollars per 1 million tokens."""

    input: float = Field(ge=0)
    output: float = Field(default=0.0, ge=0)


class RunConfig(_Strict):
    name: str = "run"
    chunking: ChunkConfig = Field(default_factory=ChunkConfig)
    embedding: EmbeddingConfig | None = None  # not needed for sparse-only retrieval
    extraction: ExtractionConfig | None = None  # only for graph retrieval
    retrieval: Retrieval = Field(default_factory=DenseRetrieval)
    generation: GenerationConfig
    judge: JudgeConfig
    # Model name -> price. Written by the user because providers change prices often.
    # Only used to report the cost, so it never triggers an index rebuild.
    prices: dict[str, Price] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _embedding_rules(self):
        needs = self.retrieval.mode != "sparse"
        if needs and self.embedding is None:
            self.embedding = EmbeddingConfig()  # sensible default, explicit in snapshot
        if not needs and self.embedding is not None:
            raise ValueError("embedding is not used when retrieval.mode is 'sparse'")
        return self

    @model_validator(mode="after")
    def _extraction_rules(self):
        if self.retrieval.mode == "graph" and self.extraction is None:
            raise ValueError("graph retrieval needs an extraction model")
        if self.retrieval.mode != "graph" and self.extraction is not None:
            raise ValueError("extraction is only used when retrieval.mode is 'graph'")
        return self

    def build_config(self) -> dict:
        """Everything that decides what the index contains.

        `mode` is not here: dense and hybrid use the same chunks and vectors, so they
        share one index. Sparse has no embedding, so it gets its own.
        """
        build = {
            "chunking": self.chunking.model_dump(),
            "embedding": self.embedding.model_dump(exclude={"requests_per_minute"})
            if self.embedding
            else None,
        }
        if self.extraction:  # absent otherwise, so that older indexes keep their id
            # Reaching the output limit is an error, so the limit never changes the graph.
            build["extraction"] = self.extraction.model_dump(
                exclude={"requests_per_minute", "max_output_tokens"}
            )
        return build

    @property
    def uses_mock(self) -> bool:
        parts = [self.embedding, self.extraction, self.generation, self.judge]
        return any(p is not None and p.provider == "mock" for p in parts)

    def index_fingerprint(self) -> str:
        """Same fingerprint => same index can be reused (top_k, generation, judge
        changes do not trigger a rebuild)."""
        import json

        blob = json.dumps(self.build_config(), sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()[:16]

    def snapshot(self) -> str:
        """Full JSON stored with every run so it stays reproducible."""
        return self.model_dump_json(indent=2)
