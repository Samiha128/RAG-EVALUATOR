import hashlib
import math

from ..text import key_words


class FakeEmbedder:
    """Offline embedder for tests and the mock provider. Texts that share words get
    similar vectors, but it does not know synonyms like a real model."""

    def __init__(self, dimensions: int = 512):
        self.dimensions = dimensions
        self.tokens_used = 0

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        for word in sorted(key_words(text)):
            # Not hash(): Python randomizes it on every run.
            digest = hashlib.sha256(word.encode()).digest()
            vector[int.from_bytes(digest[:4], "big") % self.dimensions] += 1.0
        norm = math.sqrt(sum(x * x for x in vector)) or 1.0
        return [x / norm for x in vector]
