import pytest

from ragscope.config import EmbeddingConfig
from ragscope.embeddings import FakeEmbedder, OpenAICompatibleEmbedder, create_embedder
from ragscope.provider_api import ProviderError


class FakeApi:
    def __init__(self, body=None):
        self.body = body
        self.payloads = []

    def post(self, path, payload):
        assert path == "embeddings"
        self.payloads.append(payload)
        if self.body is not None:
            return self.body
        texts = payload["input"]
        data = [{"index": i, "embedding": [float(len(t)), 1.0]} for i, t in enumerate(texts)]
        data.reverse()  # order is not guaranteed
        return {"data": data, "usage": {"total_tokens": len(texts)}}


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def test_fake_is_deterministic_and_ranks_shared_words_higher():
    e = FakeEmbedder()
    query = e.embed_query("capital of france")
    close, far = e.embed_documents(["paris is the capital of france", "dogs bark loudly"])
    assert query == e.embed_query("capital of france")
    assert dot(query, close) > dot(query, far)


def test_batches_keep_order_and_count_tokens():
    api = FakeApi()
    e = OpenAICompatibleEmbedder(api, "m", batch_size=2)
    vectors = e.embed_documents(["a", "bb", "ccc", "dddd", "eeeee"])
    assert [v[0] for v in vectors] == [1, 2, 3, 4, 5]
    assert len(api.payloads) == 3
    assert e.tokens_used == 5


def test_dimensions_are_sent_only_when_set():
    api = FakeApi()
    OpenAICompatibleEmbedder(api, "m", dimensions=2).embed_query("hi")
    OpenAICompatibleEmbedder(api, "m").embed_query("hi")
    assert api.payloads == [
        {"model": "m", "input": ["hi"], "dimensions": 2},
        {"model": "m", "input": ["hi"]},
    ]


def test_no_documents_means_no_request():
    api = FakeApi()
    assert OpenAICompatibleEmbedder(api, "m").embed_documents([]) == []
    assert api.payloads == []


def test_wrong_vector_size_is_rejected():
    with pytest.raises(ProviderError, match="99"):
        OpenAICompatibleEmbedder(FakeApi(), "m", dimensions=99).embed_query("abc")


@pytest.mark.parametrize("body", [{"data": []}, {"data": None}, {"error": "x"}])
def test_unexpected_response_is_rejected(body):
    with pytest.raises(ProviderError):
        OpenAICompatibleEmbedder(FakeApi(body), "m").embed_query("abc")


def test_empty_text_is_rejected():
    with pytest.raises(ValueError):
        OpenAICompatibleEmbedder(FakeApi(), "m").embed_query("  ")


def test_factory_uses_config_and_its_own_key():
    config = EmbeddingConfig(model="text-embedding-3-large", dimensions=256)
    e = create_embedder(config, env={"OPENAI_API_KEY": "o", "EMBEDDING_API_KEY": "e"})
    assert (e.model, e.dimensions, e.api.api_key) == ("text-embedding-3-large", 256, "e")


def test_jina_is_told_which_texts_are_questions():
    config = EmbeddingConfig(base_url="https://api.jina.ai/v1", model="m")
    e = create_embedder(config, env={"JINA_API_KEY": "j"})
    assert e.api.api_key == "j"
    e.api = FakeApi()
    e.embed_documents(["a"])
    e.embed_query("b")
    assert [p["task"] for p in e.api.payloads] == ["retrieval.passage", "retrieval.query"]


def test_a_provider_that_sends_no_index():
    api = FakeApi({"data": [{"embedding": [1.0]}, {"embedding": [2.0]}]})
    assert OpenAICompatibleEmbedder(api, "m").embed_documents(["a", "b"]) == [[1.0], [2.0]]
