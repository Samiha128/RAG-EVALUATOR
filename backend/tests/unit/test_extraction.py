import pytest

from ragscope.config import ExtractionConfig
from ragscope.extraction import LLMExtractor, MockExtractor, create_extractor
from ragscope.generation import Completion, OutputLimitError
from ragscope.provider_api import ProviderError

GOOD = """```json
{"entities": ["HR portal", " HR portal "],
 "relations": [{"source": "HR portal", "relation": "requires", "target": "VPN"},
               {"source": " ", "relation": "is", "target": "VPN"}]}
```"""


class FakeModel:
    def __init__(self, *replies):
        self.replies = list(replies)

    def complete(self, system, user):
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return Completion(text=reply, input_tokens=100, output_tokens=10)


def test_reads_the_graph_and_adds_entities_missing_from_the_list():
    graph = LLMExtractor(FakeModel(GOOD)).extract("text")
    assert graph.entities == ["HR portal", "VPN"]
    assert [(r.source, r.target) for r in graph.relations] == [("HR portal", "VPN")]


@pytest.mark.parametrize("bad", ["sorry", '{"entities": "HR"}', "[]"])
def test_bad_json_is_asked_again_and_both_calls_are_counted(bad):
    extractor = LLMExtractor(FakeModel(bad, GOOD))
    assert extractor.extract("text").entities
    assert (extractor.input_tokens, extractor.output_tokens) == (200, 20)


def test_no_graph_is_an_error_not_an_empty_graph():
    with pytest.raises(ProviderError, match="JSON"):
        LLMExtractor(FakeModel("sorry", "sorry")).extract("text")


def test_a_cut_answer_is_asked_again_once():
    cut = OutputLimitError("too long")
    assert LLMExtractor(FakeModel(cut, GOOD)).extract("text").entities
    with pytest.raises(OutputLimitError):
        LLMExtractor(FakeModel(cut, cut)).extract("text")


def test_groq_default_of_1024_tokens_is_not_used():
    config = ExtractionConfig(base_url="http://localhost:1/v1", model="m", reasoning_effort="low")
    payload = create_extractor(config, {})._model.settings
    assert payload == {"max_completion_tokens": 4096, "reasoning_effort": "low"}


def test_mock_links_the_names_of_a_sentence():
    graph = MockExtractor().extract("Send it in the HR portal with the VPN. Nimbus Pay is new.")
    assert graph.entities == ["HR", "VPN", "Nimbus Pay"]
    assert [(r.source, r.target) for r in graph.relations] == [("HR", "VPN")]


def test_factory():
    assert isinstance(
        create_extractor(ExtractionConfig(provider="mock", model="mock"), {}), MockExtractor
    )
    groq = ExtractionConfig(base_url="https://api.groq.com/openai/v1", model="m")
    with pytest.raises(ProviderError, match="EXTRACTION_API_KEY"):
        create_extractor(groq, {})
