import os
from collections.abc import Mapping

from ..config import ExtractionConfig, GenerationConfig, JudgeConfig
from ..provider_api import ProviderApi, find_api_key
from .chat import ChatModel, OpenAICompatibleChat
from .mock import MockChat


def create_chat_model(
    config: ExtractionConfig | GenerationConfig | JudgeConfig,
    key_variable: str,
    env: Mapping[str, str] = os.environ,
) -> OpenAICompatibleChat:
    key = find_api_key(config.base_url, key_variable, env)
    return OpenAICompatibleChat(
        ProviderApi(config.base_url, key, requests_per_minute=config.requests_per_minute),
        model=config.model,
        temperature=config.temperature,
        max_output_tokens=config.max_output_tokens,
        reasoning_effort=config.reasoning_effort,
    )


def create_generator(config: GenerationConfig, env: Mapping[str, str] = os.environ) -> ChatModel:
    if config.provider == "mock":
        return MockChat()
    return create_chat_model(config, "GENERATION_API_KEY", env)
