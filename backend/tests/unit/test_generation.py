import pytest

from ragscope.config import GenerationConfig
from ragscope.generation import (
    Completion,
    OpenAICompatibleChat,
    RagPipeline,
    build_prompt,
    create_generator,
)
from ragscope.ingestion import Chunk
from ragscope.provider_api import ProviderError
from ragscope.retrieval import RetrievedChunk


def reply(content="Paris", finish="stop"):
    return {
        "choices": [{"message": {"content": content}, "finish_reason": finish}],
        "usage": {"prompt_tokens": 12, "completion_tokens": 3},
    }


class FakeApi:
    def __init__(self, body):
        self.body = body
        self.payloads = []

    def timed_post(self, path, payload):
        assert path == "chat/completions"
        self.payloads.append(payload)
        return self.body, 0.5


def found(text, source="a.txt"):
    chunk = Chunk(id=text, text=text, source=source, index=0, start=0, end=len(text))
    return RetrievedChunk(chunk=chunk, score=1.0)


def test_chat_returns_text_and_tokens():
    api = FakeApi(reply(" Paris \n"))
    result = OpenAICompatibleChat(api, "m").complete("rules", "question")
    assert result == Completion(text="Paris", input_tokens=12, output_tokens=3, seconds=0.5)
    assert api.payloads[0] == {
        "model": "m",
        "messages": [
            {"role": "system", "content": "rules"},
            {"role": "user", "content": "question"},
        ],
    }


def test_temperature_zero_is_sent():
    api = FakeApi(reply())
    OpenAICompatibleChat(api, "m", temperature=0.0).complete("s", "u")
    assert api.payloads[0]["temperature"] == 0.0


def test_limits_are_sent_only_when_chosen():
    api = FakeApi(reply())
    OpenAICompatibleChat(api, "m", max_output_tokens=99, reasoning_effort="low").complete("s", "u")
    assert api.payloads[0]["max_completion_tokens"] == 99
    assert api.payloads[0]["reasoning_effort"] == "low"


@pytest.mark.parametrize(
    "body",
    [{}, {"choices": []}, reply(None), reply("  "), reply("Par", finish="length")],
)
def test_unusable_answers_are_errors(body):
    with pytest.raises(ProviderError):
        OpenAICompatibleChat(FakeApi(body), "m").complete("s", "u")


def test_prompt_contains_sources_and_question():
    prompt = build_prompt("How many days?", [found("22 days", "holiday.txt"), found("9 am")])
    assert prompt == (
        "Context:\n[1] (holiday.txt)\n22 days\n\n[2] (a.txt)\n9 am\n\nQuestion: How many days?"
    )
    assert "(nothing found)" in build_prompt("q", [])


class FakeRetriever:
    def retrieve(self, query, top_k):
        return [found("one"), found("two"), found("three")][:top_k]


class FakeModel:
    def complete(self, system, user):
        self.seen = (system, user)
        return Completion(text="answer", input_tokens=5, output_tokens=1, seconds=0.5)


def test_pipeline_gives_the_model_what_was_retrieved():
    model = FakeModel()
    result = RagPipeline(FakeRetriever(), model, "rules", top_k=2).ask("q?")
    assert model.seen == ("rules", build_prompt("q?", result.contexts))
    assert [c.chunk.text for c in result.contexts] == ["one", "two"]
    assert (result.answer, result.input_tokens, result.output_tokens) == ("answer", 5, 1)
    assert result.retrieval_seconds >= 0 and result.generation_seconds == 0.5


def test_empty_question_is_rejected():
    with pytest.raises(ValueError):
        RagPipeline(FakeRetriever(), FakeModel(), "rules", top_k=2).ask(" ")


def test_factory_uses_config_and_its_own_key():
    config = GenerationConfig(model="gpt-6-luna")
    chat = create_generator(config, env={"OPENAI_API_KEY": "o", "GENERATION_API_KEY": "g"})
    assert (chat.model, chat.settings, chat.api.api_key) == ("gpt-6-luna", {}, "g")
