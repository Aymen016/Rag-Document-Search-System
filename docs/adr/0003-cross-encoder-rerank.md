# 0003. Cross-encoder rerank after cheap retrieval

Status: Accepted (reasoning to be confirmed by the author)

## Context
Fast retrieval scores query and passage separately. A model that reads both together ranks better but is too slow to run on the whole corpus.

## Decision
Retrieve 25 candidates cheaply, then rerank to 5 with a local cross-encoder (`bge-reranker-base`). Cohere is an optional alternative.

## Consequences
- Better ordering of the few chunks that reach the LLM.
- Adds CPU latency per query. Not yet measured under load.
- The reranker score is what the confidence gate uses (ADR 0004).
