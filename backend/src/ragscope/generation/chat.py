from typing import Protocol

from pydantic import BaseModel

from ..provider_api import ProviderApi, ProviderError


class Completion(BaseModel):
    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    seconds: float = 0.0


class OutputLimitError(ProviderError):
    """The answer was cut because it is too long."""


class ChatModel(Protocol):
    def complete(self, system: str, user: str) -> Completion: ...


class OpenAICompatibleChat:
    """Calls POST {base_url}/chat/completions (OpenAI, Ollama, OpenRouter...)."""

    def __init__(
        self,
        api: ProviderApi,
        model: str,
        temperature: float | None = None,
        max_output_tokens: int | None = None,
        reasoning_effort: str | None = None,
    ):
        self.api = api
        self.model = model
        settings = {
            "temperature": temperature,
            "max_completion_tokens": max_output_tokens,
            "reasoning_effort": reasoning_effort,
        }
        # Some models refuse a setting they do not know, so only send what was chosen.
        self.settings = {k: v for k, v in settings.items() if v is not None}

    def complete(self, system: str, user: str) -> Completion:
        payload: dict = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            **self.settings,
        }

        body, seconds = self.api.timed_post("chat/completions", payload)
        try:
            choice = body["choices"][0]
            text = choice["message"]["content"]
        except (KeyError, IndexError, TypeError) as e:
            raise ProviderError("the provider returned no usable answer") from e
        # A cut or empty answer would get a bad score that is not the RAG's fault.
        if choice.get("finish_reason") == "length":
            raise OutputLimitError(
                f"model {self.model!r} reached its output limit: "
                "raise max_output_tokens or lower reasoning_effort in the config"
            )
        if not text or not text.strip():
            raise ProviderError(f"model {self.model!r} returned an empty answer")

        usage = body.get("usage") or {}
        return Completion(
            text=text.strip(),
            input_tokens=usage.get("prompt_tokens", 0),
            output_tokens=usage.get("completion_tokens", 0),
            seconds=seconds,
        )
