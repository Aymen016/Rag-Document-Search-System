# 0004. Refuse on low confidence and verify citations

Status: Accepted (reasoning to be confirmed by the author)

## Context
A RAG system that answers every question will answer questions its documents do not cover, and models cite sources that were never provided.

## Decision
If the top rerank score is below `CONFIDENCE_THRESHOLD` (0.15), return a fixed "not enough information" response and do not call the LLM. After generation, check every cited ID against the chunks actually sent. Invalid IDs are reported as hallucinated and not rendered as citations. Alternative citation formats some models emit are also recognised.

## Consequences
- Saves cost and avoids confident wrong answers on unanswerable questions.
- The threshold is a single tunable number, not a measured optimum. The eval set includes unanswerable questions so refusal precision, recall and false-refusal rate can be measured.
- The check proves a citation points at a real chunk, not that the chunk supports the claim.
