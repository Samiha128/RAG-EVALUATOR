import re
from itertools import pairwise

from ..retrieval import ChunkGraph, Relation

# "Nimbus Pay", "VPN-809". Two capitalized words in a row, or one that is not first in
# its sentence, where every word has a capital.
_NAME = re.compile(r"[A-Z][\w-]*(?: [A-Z][\w-]*)+|(?<=[\w,] )[A-Z][\w-]*")


class MockExtractor:
    """Finds the names by their capital letters, and links those of the same sentence."""

    input_tokens = 0
    output_tokens = 0

    def extract(self, text: str) -> ChunkGraph:
        entities: list[str] = []
        relations: list[Relation] = []
        for sentence in re.split(r"(?<=[.!?])\s+|\n+", text):
            names = list(dict.fromkeys(_NAME.findall(sentence)))
            entities += names
            relations += [
                Relation(source=a, relation="same sentence", target=b) for a, b in pairwise(names)
            ]
        return ChunkGraph(entities=list(dict.fromkeys(entities)), relations=relations)
