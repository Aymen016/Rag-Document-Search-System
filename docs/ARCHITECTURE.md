# Architecture

A RAG system for messy technical documents (PDF, Markdown, HTML, CSV, JSONL). It answers with citations, and refuses when the evidence is weak.

```mermaid
flowchart LR
    subgraph Ingestion
        A[Raw docs] --> B[Format loaders<br/>ingest/loaders.py]
        B --> C[Structure-aware chunker<br/>ingest/chunker.py]
        C --> D[(chunks.jsonl)]
    end
    subgraph Indexing
        D --> E[Local embeddings<br/>bge-small]
        D --> F[BM25 index]
        E --> G[(ChromaDB)]
    end
    subgraph "Query time (api/main.py /chat)"
        Q[Question] --> H[Hybrid search<br/>BM25 + vectors, RRF, top 25]
        G --> H
        F --> H
        H --> I[Cross-encoder rerank<br/>top 5]
        I --> J{Top score at or above<br/>CONFIDENCE_THRESHOLD?}
        J -->|no| K[Refuse, LLM not called]
        J -->|yes| L[LLM, citation-aware prompt]
        L --> M[Verify every cited ID<br/>was in the context]
        M --> N[SSE stream to the React UI]
        L -.->|provider down| ERR[error event]
    end
```

## Components

| Component | File | Responsibility |
|---|---|---|
| Loaders | `ingest/loaders.py` | One loader per format. Ingest errors are logged to `INGEST_ERROR_LOG`. |
| Chunker | `ingest/chunker.py` | Splits on headings, never splits code blocks or tables, overlaps oversized sections, prefixes each chunk with its document and section path. |
| Hybrid search | `retrieval/search.py` | BM25 plus vector search fused with Reciprocal Rank Fusion. Chunk IDs hash the text, since `source_path` plus index is not unique. |
| Reranker | `retrieval/rerank.py` | Local cross-encoder (or Cohere). |
| Generation | `generation/answer.py` | Confidence gate, streaming, citation verification, failure events. |
| LLM clients | `generation/llm_client.py` | Groq, Gemini, OpenAI, Anthropic behind one `stream()` interface. |
| API | `api/main.py` | `/chat` (SSE), `/ingest/*`, `/sources`, `/feedback`, `/health`. |
| Eval | `eval/` | Gold question set, retrieval and answer metrics. |

Tunables live in `config.py` and `.env`: `RETRIEVAL_TOP_K` (25), `RERANK_TOP_K` (5), `CONFIDENCE_THRESHOLD` (0.15), `MAX_CHUNK_TOKENS` (500), `CHUNK_OVERLAP_RATIO` (0.15).

See `docs/adr/` for why the main choices were made.
