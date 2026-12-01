# 0002. Structure-aware chunking

Status: Accepted (reasoning to be confirmed by the author)

## Context
Fixed-size chunking slices code blocks and tables in half, which makes the pieces unreadable and unretrievable.

## Decision
Split on headings. Never split inside a fenced code block or a markdown table, even if the chunk exceeds the target size. Split oversized sections on paragraph boundaries with about 15% overlap. Prefix every chunk with "document > section path" so it makes sense on its own and citations are precise.

## Consequences
- Chunks match how people read the docs, and citations name a section.
- Chunk sizes vary and can exceed `MAX_CHUNK_TOKENS`.
- Token counts are estimated at 4 characters per token, not measured with the embedding model's tokenizer.
