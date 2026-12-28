from collections import defaultdict

from ..ingestion import Chunk
from .base import ChunkGraph, RetrievedChunk, Retriever


class GraphRetriever:
    """Dense search finds the entry chunks, the graph finds the chunks connected to them.

    The whole graph is in memory, like the BM25 index: it is small, and following links
    in Python is easier to read than a recursive SQL query.
    """

    def __init__(
        self,
        dense: Retriever,
        chunks: list[Chunk],
        graphs: dict[str, ChunkGraph],
        entry_k: int,
        hops: int,
    ):
        self._dense = dense
        self._chunks = {c.id: c for c in chunks}
        self._entry_k = entry_k
        self._hops = hops
        self._names: dict[str, str] = {}  # how to show an entity: "vpn" -> "VPN"
        self._mentions: dict[str, set[str]] = {}  # chunk id -> entities
        self._mentioned_in: defaultdict[str, set[str]] = defaultdict(set)  # and the reverse
        self._neighbours: defaultdict[str, set[str]] = defaultdict(set)
        for chunk_id, graph in graphs.items():
            self._mentions[chunk_id] = {self._key(name) for name in graph.entities}
            for entity in self._mentions[chunk_id]:
                self._mentioned_in[entity].add(chunk_id)
            for r in graph.relations:
                source, target = self._key(r.source), self._key(r.target)
                # A question can be asked from both sides, so the direction is ignored.
                self._neighbours[source].add(target)
                self._neighbours[target].add(source)

    def retrieve(self, query: str, top_k: int) -> list[RetrievedChunk]:
        dense = self._dense.retrieve(query, top_k)
        entries = dense[: self._entry_k]
        found = entries + self._linked_to([e.chunk.id for e in entries])
        # Not enough links: complete with the next dense results, so that every mode
        # gives the same number of chunks and can be compared.
        seen = {r.chunk.id for r in found}
        found += [r for r in dense if r.chunk.id not in seen]
        return found[:top_k]

    def _linked_to(self, entry_ids: list[str]) -> list[RetrievedChunk]:
        """Best connected chunks first."""
        links: defaultdict[str, list[tuple[float, str]]] = defaultdict(list)
        for entity, distance in self._reachable(entry_ids).items():
            # An entity that is everywhere ("employee") connects nothing in particular.
            mentioned_in = self._mentioned_in[entity]
            weight = 0.5**distance / max(1, len(mentioned_in))
            for chunk_id in mentioned_in - set(entry_ids):
                links[chunk_id].append((weight, entity))
        found = [
            RetrievedChunk(
                chunk=self._chunks[chunk_id],
                score=sum(weight for weight, _ in reasons),
                linked_by=self._names[max(reasons)[1]],
            )
            for chunk_id, reasons in links.items()
        ]
        return sorted(found, key=lambda r: (-r.score, r.chunk.id))

    def _reachable(self, entry_ids: list[str]) -> dict[str, int]:
        """Entity -> number of relations between it and the entry chunks."""
        current = {e for chunk_id in entry_ids for e in self._mentions.get(chunk_id, ())}
        distances = dict.fromkeys(current, 0)
        for distance in range(1, self._hops + 1):
            current = {n for e in current for n in self._neighbours[e]} - distances.keys()
            distances |= dict.fromkeys(current, distance)
        return distances

    def _key(self, name: str) -> str:
        """The LLM does not always write a name the same way: "The VPN" and "vpn"."""
        key = " ".join(name.casefold().split()).removeprefix("the ")
        self._names.setdefault(key, name)
        return key
