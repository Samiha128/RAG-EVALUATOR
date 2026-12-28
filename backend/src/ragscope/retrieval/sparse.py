import math
from collections import Counter, defaultdict

from ..ingestion import Chunk
from ..text import tokenize
from .base import RetrievedChunk

_K1 = 1.5  # how fast repeating a word stops helping
_B = 0.75  # how much long chunks are penalized


class SparseRetriever:
    """Search by exact words, using BM25: rare words count more than common ones.

    Keeps the index in memory, so create one per run, not one per question.
    """

    def __init__(self, chunks: list[Chunk]):
        self._chunks = chunks
        self._lengths: list[int] = []
        # word -> [(position of the chunk, how many times the word appears in it)]
        self._postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for i, chunk in enumerate(chunks):
            words = tokenize(chunk.text)
            self._lengths.append(len(words))
            for word, count in Counter(words).items():
                self._postings[word].append((i, count))
        self._avg_length = (sum(self._lengths) / len(chunks) if chunks else 0) or 1.0

    def retrieve(self, query: str, top_k: int) -> list[RetrievedChunk]:
        """Chunks that share no word with the query are never returned."""
        scores: dict[int, float] = defaultdict(float)
        for word in dict.fromkeys(tokenize(query)):
            postings = self._postings.get(word, [])
            n = len(postings)
            idf = math.log(1 + (len(self._chunks) - n + 0.5) / (n + 0.5))
            for i, count in postings:
                length_penalty = 1 - _B + _B * self._lengths[i] / self._avg_length
                scores[i] += idf * count * (_K1 + 1) / (count + _K1 * length_penalty)
        best = sorted(scores.items(), key=lambda s: (-s[1], self._chunks[s[0]].id))[:top_k]
        return [RetrievedChunk(chunk=self._chunks[i], score=score) for i, score in best]
