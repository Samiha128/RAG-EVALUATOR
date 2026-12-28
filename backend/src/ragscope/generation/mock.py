import re

from ..text import key_words
from .chat import Completion

NO_ANSWER = "The documents do not give this information."


class MockChat:
    """Answers without an LLM: copies the sentence that shares the most words with the
    question. Good enough to try the program for free, not to judge a real RAG."""

    def complete(self, system: str, user: str) -> Completion:
        context, _, question = user.rpartition("\n\nQuestion: ")
        wanted = key_words(question)
        passages = re.sub(r"(?m)^\[\d+\] \(.*\)$", "", context.removeprefix("Context:"))
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", passages) if s.strip()]
        best = max(sentences, key=lambda s: len(wanted & key_words(s)), default="")
        shared = len(wanted & key_words(best))
        # One shared word is usually a coincidence.
        return Completion(text=best if shared >= 2 else NO_ANSWER)
