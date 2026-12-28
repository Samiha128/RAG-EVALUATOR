from ..provider_api import ProviderApi, ProviderError


class OpenAICompatibleEmbedder:
    """Calls POST {base_url}/embeddings (OpenAI, Jina, Gemini, Ollama...)."""

    def __init__(
        self,
        api: ProviderApi,
        model: str,
        dimensions: int | None = None,
        batch_size: int = 64,
        *,
        document_options: dict | None = None,
        query_options: dict | None = None,
    ):
        self.api = api
        self.model = model
        self.dimensions = dimensions
        self.batch_size = batch_size
        # Extra fields for models that embed a question and a document differently.
        self._document_options = document_options or {}
        self._query_options = query_options or {}
        self.tokens_used = 0  # needed later to report the cost of a run

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            vectors.extend(
                self._embed_batch(texts[i : i + self.batch_size], self._document_options)
            )
        return vectors

    def embed_query(self, text: str) -> list[float]:
        return self._embed_batch([text], self._query_options)[0]

    def _embed_batch(self, texts: list[str], options: dict) -> list[list[float]]:
        if any(not t.strip() for t in texts):
            raise ValueError("cannot embed an empty text")
        payload: dict = {"model": self.model, "input": texts, **options}
        if self.dimensions is not None:
            payload["dimensions"] = self.dimensions

        body = self.api.post("embeddings", payload)
        try:
            # The index gives the order. Some providers leave it out: then trust the order.
            by_index = {
                item.get("index", i): item["embedding"] for i, item in enumerate(body["data"])
            }
            vectors = [by_index[i] for i in range(len(texts))]
        except (KeyError, TypeError, AttributeError) as e:
            raise ProviderError("the provider returned no usable embeddings") from e
        if self.dimensions is not None and any(len(v) != self.dimensions for v in vectors):
            raise ProviderError(
                f"model {self.model!r} did not return vectors of size {self.dimensions}"
            )
        self.tokens_used += (body.get("usage") or {}).get("total_tokens", 0)
        return vectors
