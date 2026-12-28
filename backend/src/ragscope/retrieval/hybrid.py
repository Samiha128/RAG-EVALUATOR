from .base import RetrievedChunk, Retriever

_RRF_K = 60  # standard value: keeps the first ranks from dominating completely


class HybridRetriever:
    """Runs both searches and merges them with weighted Reciprocal Rank Fusion.

    RRF only looks at ranks, because dense and sparse scores are on different scales.
    """

    def __init__(self, dense: Retriever, sparse: Retriever, dense_weight: float = 0.5):
        self._sources = [(dense, dense_weight), (sparse, 1 - dense_weight)]

    def retrieve(self, query: str, top_k: int) -> list[RetrievedChunk]:
        # Look further than top_k: a chunk ranked 6th by both searches can beat
        # a chunk ranked 1st by only one of them.
        candidates = max(top_k * 4, 20)
        scores: dict[str, float] = {}
        chunks = {}
        for retriever, weight in self._sources:
            if weight == 0:
                continue
            for rank, found in enumerate(retriever.retrieve(query, candidates), start=1):
                chunk = found.chunk
                chunks[chunk.id] = chunk
                scores[chunk.id] = scores.get(chunk.id, 0.0) + weight / (_RRF_K + rank)
        best = sorted(scores.items(), key=lambda s: (-s[1], s[0]))[:top_k]
        return [RetrievedChunk(chunk=chunks[i], score=score) for i, score in best]
