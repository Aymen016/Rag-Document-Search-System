# Architecture decision records

**Status of the "Why" sections:** drafted from the code and its comments. Context and Decision describe what the code does. The author should confirm or correct the reasoning, and several "Consequences" are untested claims. They are marked as such.

| ADR | Decision |
|---|---|
| [0001](0001-hybrid-search-rrf.md) | Hybrid BM25 plus vector search with RRF |
| [0002](0002-structure-aware-chunking.md) | Structure-aware chunking |
| [0003](0003-cross-encoder-rerank.md) | Cross-encoder rerank after cheap retrieval |
| [0004](0004-confidence-gate-and-citation-check.md) | Refuse on low confidence and verify citations |
| [0005](0005-provider-abstraction-local-defaults.md) | Provider abstraction with local, free defaults |
