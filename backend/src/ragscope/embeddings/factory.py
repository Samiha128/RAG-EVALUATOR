import os
from collections.abc import Mapping
from urllib.parse import urlsplit

from ..config import EmbeddingConfig
from ..provider_api import ProviderApi, find_api_key
from .fake import FakeEmbedder
from .openai_compatible import OpenAICompatibleEmbedder


def create_embedder(
    config: EmbeddingConfig, env: Mapping[str, str] = os.environ
) -> OpenAICompatibleEmbedder | FakeEmbedder:
    """Turn the user's config into a working embedder. The key comes from `env`."""
    if config.provider == "mock":
        return FakeEmbedder()
    key = find_api_key(config.base_url, "EMBEDDING_API_KEY", env)
    # Jina needs to know which side of the search a text is on, otherwise it uses a
    # general mode made for comparing similar texts.
    jina = urlsplit(config.base_url).hostname == "api.jina.ai"
    return OpenAICompatibleEmbedder(
        ProviderApi(config.base_url, key, requests_per_minute=config.requests_per_minute),
        model=config.model,
        dimensions=config.dimensions,
        document_options={"task": "retrieval.passage"} if jina else None,
        query_options={"task": "retrieval.query"} if jina else None,
    )
