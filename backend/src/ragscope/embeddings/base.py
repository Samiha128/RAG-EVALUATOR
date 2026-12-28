from typing import Protocol


class EmbeddingProvider(Protocol):
    """What the retriever needs from an embedder, whoever the vendor is."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """One vector per text, in the same order."""
        ...

    def embed_query(self, text: str) -> list[float]: ...
