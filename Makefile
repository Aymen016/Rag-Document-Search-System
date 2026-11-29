.PHONY: corpus ingest index validate eval eval-retrieval test

corpus:            ## download the pinned Kubernetes docs subset
	python scripts/fetch_corpus.py

ingest:            ## parse and chunk data/raw into data/processed/chunks.jsonl
	python -m ingest.pipeline

index: ingest      ## build the Chroma + BM25 indexes
	python -m retrieval.search --build

validate:          ## check gold labels against the corpus
	python -m eval.validate_testset

eval-retrieval:    ## retrieval metrics only, no API key needed
	python -m eval.run_eval --no-generation

eval:              ## full evaluation incl. generation (needs an LLM key in .env)
	python -m eval.run_eval --sleep 2

test:
	pytest tests -q
