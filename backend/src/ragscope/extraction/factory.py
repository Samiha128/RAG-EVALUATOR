import os
from collections.abc import Mapping

from ..config import ExtractionConfig
from ..generation import create_chat_model
from .extractor import LLMExtractor
from .mock import MockExtractor


def create_extractor(
    config: ExtractionConfig, env: Mapping[str, str] = os.environ
) -> LLMExtractor | MockExtractor:
    if config.provider == "mock":
        return MockExtractor()
    return LLMExtractor(create_chat_model(config, "EXTRACTION_API_KEY", env))
