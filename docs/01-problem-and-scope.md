# Problem and scope

## The problem

Someone builds a RAG, a chatbot that answers from their own documents, and keeps changing it:
chunk size, embedding model, retrieval strategy, LLM. They have no way to know whether a change
made the answers better or worse, so they judge by eye: "it looks good to me".

## The goal

A tool that measures the quality of a RAG with numbers that can be compared, and that shows
where a problem comes from: the retrieval or the generation.

## What is measured

| Metric | Question |
| --- | --- |
| Faithfulness | Is everything in the answer supported by the retrieved text? |
| Answer relevancy | Does the answer address the question? |
| Context precision | Do the useful chunks come first? |
| Context recall | Did the search find every passage it needed? |
| Correctness | Does the answer match the expected one? |

Latency, tokens and cost are reported next to these scores.

## In scope

- `.txt` documents and a test set in JSON: questions, expected answers and the passages needed.
- Two strategies: vector search (sparse, dense, hybrid) and Graph RAG.
- One config for each run, saved in its report, so that a result can be reproduced.
- Comparison between runs, down to the question.
- A command line and a web interface on top of the same engine.
- Providers and models chosen in the config, including free ones.

## Out of scope

- Accounts and multiple users.
- Agentic strategies and managed cloud search.
- Other document formats, such as PDF and Word.

## Not a goal

This is not a tool for building a RAG for production. It evaluates them.

## Success criteria

1. One command evaluates a test set of 10 questions or more.
2. Two strategies can be compared with numbers.
3. Results can be reproduced: the config is saved with every run.
