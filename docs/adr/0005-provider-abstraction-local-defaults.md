# 0005. Provider abstraction with local, free defaults

Status: Accepted (reasoning to be confirmed by the author)

## Context
The project should run for free on a laptop, and not be tied to one vendor.

## Decision
Embeddings and reranking run locally by default. Generation uses Groq's free tier by default, behind a small `LLMClient.stream()` interface with Gemini, OpenAI and Anthropic implementations. Everything downstream only calls `stream()`. SDK timeouts and retries are configured centrally.

## Consequences
- Zero cost to try, easy to compare providers.
- Local models need a first-time download and CPU time.
- The Gemini client is a thinner implementation than the others.
