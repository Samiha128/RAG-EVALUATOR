from ragscope.ingestion import Chunk
from ragscope.retrieval import ChunkGraph, GraphRetriever, Relation, RetrievedChunk


class Ranked:
    """Dense search with a fixed ranking."""

    def __init__(self, names):
        self.names = names

    def retrieve(self, query, top_k):
        return [RetrievedChunk(chunk=chunk(n), score=0.9) for n in self.names[:top_k]]


def chunk(name):
    return Chunk(id=name, text=name, source="a.txt", index=0, start=0, end=1)


def graph(*entities, relations=()):
    return ChunkGraph(
        entities=list(entities),
        relations=[Relation(source=a, relation="r", target=b) for a, b in relations],
    )


def search(ranking, graphs, top_k=3, entry_k=1, hops=1):
    chunks = [chunk(n) for n in sorted({*ranking, *graphs})]
    return GraphRetriever(Ranked(ranking), chunks, graphs, entry_k, hops).retrieve("q", top_k)


def ids(found):
    return [r.chunk.id for r in found]


def test_a_chunk_that_shares_an_entity_passes_before_the_dense_ranking():
    graphs = {"leave": graph("the HR  Portal"), "login": graph("HR portal"), "food": graph("Meal")}
    found = search(["leave", "food", "login"], graphs)
    assert ids(found) == ["leave", "login", "food"]
    assert [r.linked_by for r in found] == ["", "the HR  Portal", ""]


# start -- A -> B -> C: "one" mentions B, "two" mentions C.
CHAIN = {
    "start": graph("A"),
    "map": graph(relations=[("A", "B"), ("B", "C")]),
    "one": graph("B"),
    "two": graph("C"),
}


def test_hops_is_the_number_of_relations_followed():
    assert ids(search(["start"], CHAIN, hops=0)) == ["start"]
    assert ids(search(["start"], CHAIN, hops=1)) == ["start", "one"]
    assert ids(search(["start"], CHAIN, hops=2)) == ["start", "one", "two"]


def test_relations_are_followed_in_both_directions():
    graphs = {"start": graph("B"), "map": graph(relations=[("A", "B")]), "one": graph("A")}
    assert ids(search(["start"], graphs)) == ["start", "one"]


def test_a_rare_entity_is_a_stronger_link_than_a_common_one():
    graphs = {
        "start": graph("Employee", "VPN"),
        "a": graph("Employee"),
        "b": graph("Employee"),
        "c": graph("VPN"),
    }
    assert ids(search(["start"], graphs, top_k=2)) == ["start", "c"]


def test_never_more_than_top_k_and_no_duplicates():
    graphs = {n: graph("A") for n in "abcde"}
    found = search(list("abcde"), graphs, top_k=4, entry_k=2)
    assert ids(found) == ["a", "b", "c", "d"]


def test_without_links_it_is_the_dense_ranking():
    assert ids(search(["a", "b", "c"], {})) == ["a", "b", "c"]
