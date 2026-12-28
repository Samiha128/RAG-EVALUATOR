import json
import re
import unicodedata
from typing import TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)

# fmt: off
_COMMON_WORDS = frozenset({
    "a", "an", "and", "any", "are", "as", "at", "be", "by", "can", "do", "does", "for", "from",
    "get", "has", "have", "how", "i", "if", "in", "is", "it", "its", "many", "me", "much", "my",
    "no", "not", "of", "on", "or", "our", "should", "so", "that", "the", "their", "them", "then",
    "they", "this", "to", "up", "was", "we", "what", "when", "where", "which", "who", "will",
    "with", "within", "you", "your",
})
# fmt: on


def tokenize(text: str) -> list[str]:
    """Lowercase words without accents: "Congés" -> "conges"."""
    decomposed = unicodedata.normalize("NFKD", text.lower())
    return re.findall(r"\w+", "".join(c for c in decomposed if not unicodedata.combining(c)))


def key_words(text: str) -> set[str]:
    """The words that carry meaning, without "the", "is"... (English only)."""
    return {w for w in tokenize(text) if w not in _COMMON_WORDS}


def parse_json(text: str, schema: type[T]) -> T:
    """Read the JSON object even if the model wrapped it in text or ``` fences."""
    start = text.find("{")
    if start == -1:
        raise ValueError("no JSON object")
    data, _ = json.JSONDecoder().raw_decode(text[start:])
    return schema.model_validate(data)
