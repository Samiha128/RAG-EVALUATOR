import time

from pydantic import BaseModel

from ..retrieval import RetrievedChunk, Retriever
from .chat import ChatModel


class RagAnswer(BaseModel):
    """Everything the judge and the reports need about one question."""

    question: str
    answer: str
    contexts: list[RetrievedChunk]
    retrieval_seconds: float
    generation_seconds: float
    input_tokens: int
    output_tokens: int


def build_prompt(question: str, contexts: list[RetrievedChunk]) -> str:
    passages = "\n\n".join(
        f"[{i}] ({c.chunk.source})\n{c.chunk.text}" for i, c in enumerate(contexts, start=1)
    )
    return f"Context:\n{passages or '(nothing found)'}\n\nQuestion: {question}"


class RagPipeline:
    """The system under test: question -> chunks -> answer."""

    def __init__(self, retriever: Retriever, model: ChatModel, system_prompt: str, top_k: int):
        self._retriever = retriever
        self._model = model
        self._system_prompt = system_prompt
        self._top_k = top_k

    def ask(self, question: str) -> RagAnswer:
        if not question.strip():
            raise ValueError("the question is empty")
        start = time.perf_counter()
        contexts = self._retriever.retrieve(question, self._top_k)
        retrieval_seconds = time.perf_counter() - start
        completion = self._model.complete(self._system_prompt, build_prompt(question, contexts))
        return RagAnswer(
            question=question,
            answer=completion.text,
            contexts=contexts,
            retrieval_seconds=retrieval_seconds,
            generation_seconds=completion.seconds,
            input_tokens=completion.input_tokens,
            output_tokens=completion.output_tokens,
        )
