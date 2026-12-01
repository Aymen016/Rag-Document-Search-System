# 0001. Hybrid BM25 plus vector search with RRF

Status: Accepted (reasoning to be confirmed by the author)

## Context
Technical documents contain exact identifiers such as `ImagePullBackOff` or `getUserById()`. Embeddings tend to blur these, while keyword search finds them.

## Decision
Run BM25 and vector search separately and merge the rankings with Reciprocal Rank Fusion, keeping the top 25. The tokenizer lowercases and splits on non-alphanumerics, so identifiers stay single tokens.

## Consequences
- Exact strings and paraphrases both work.
- RRF needs no score calibration between the two systems.
- Whether hybrid beats vector-only here is a claim for the eval to confirm. See the Evaluation section for measured numbers once published.
