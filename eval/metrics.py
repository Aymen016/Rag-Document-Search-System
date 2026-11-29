"""
Pure scoring helpers for eval/run_eval.py. No models, no network, no API keys,
so they are unit-tested in CI (tests/test_eval_metrics.py).

Retrieval is scored at the *document* level: a chunk is relevant when its
source_path contains one of the question's gold_source_substrings. nDCG is
computed over the de-duplicated document ranking (first appearance of each
file), so a document that appears in five chunks is not rewarded five times.
"""
from __future__ import annotations

import math

REFUSAL_PHRASE = "don't have enough information"


def normalize_source(path: str) -> str:
    """Forward slashes, so gold substrings written with '/' match on Windows too."""
    return path.replace("\\", "/")


def is_relevant(chunk: dict, gold_substrings: list[str]) -> bool:
    source = normalize_source(chunk.get("source_path", ""))
    return any(sub in source for sub in gold_substrings)


def recall_at_k(ranked: list[dict], gold_substrings: list[str], k: int) -> int:
    """1 if any of the top-k chunks comes from a gold document, else 0."""
    return int(any(is_relevant(c, gold_substrings) for c in ranked[:k]))


def reciprocal_rank(ranked: list[dict], gold_substrings: list[str], k: int) -> float:
    for rank, chunk in enumerate(ranked[:k], start=1):
        if is_relevant(chunk, gold_substrings):
            return 1.0 / rank
    return 0.0


def _unique_docs(ranked: list[dict], k: int) -> list[str]:
    seen: list[str] = []
    for chunk in ranked[:k]:
        source = normalize_source(chunk.get("source_path", ""))
        if source not in seen:
            seen.append(source)
    return seen


def ndcg_at_k(ranked: list[dict], gold_substrings: list[str], k: int) -> float:
    """Binary-relevance nDCG over the de-duplicated document ranking. The ideal
    ranking puts every gold document first, so the best possible score is 1.0."""
    n_gold = len(gold_substrings)
    if n_gold == 0:
        return 0.0
    docs = _unique_docs(ranked, k)
    dcg = 0.0
    for i, doc in enumerate(docs, start=1):
        if any(sub in doc for sub in gold_substrings):
            dcg += 1.0 / math.log2(i + 1)
    ideal = sum(1.0 / math.log2(i + 1) for i in range(1, min(n_gold, k) + 1))
    return dcg / ideal if ideal else 0.0


def keywords_present(gold_keywords: list[str], answer_text: str) -> bool:
    """Every keyword must appear (case-insensitive). A keyword may list
    alternatives separated by '|', any one of which is enough."""
    text = answer_text.lower()
    return all(any(alt.lower() in text for alt in kw.split("|")) for kw in gold_keywords)


def is_refusal(answer: dict) -> bool:
    """True if the guardrail tripped OR the model itself said it lacks the info."""
    return bool(answer.get("refused")) or REFUSAL_PHRASE in answer.get("text", "").lower()


def percentile(values: list[float], pct: float) -> float | None:
    """Nearest-rank percentile; None for an empty list."""
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(pct / 100 * len(ordered)))
    return ordered[rank - 1]


def refusal_summary(rows: list[dict]) -> dict:
    """rows: dicts with 'expected_answerable' and 'refused' (bool)."""
    tp = sum(1 for r in rows if not r["expected_answerable"] and r["refused"])
    fp = sum(1 for r in rows if r["expected_answerable"] and r["refused"])
    fn = sum(1 for r in rows if not r["expected_answerable"] and not r["refused"])
    answerable = sum(1 for r in rows if r["expected_answerable"])
    unanswerable = sum(1 for r in rows if not r["expected_answerable"])
    return {
        "refusal_precision": tp / (tp + fp) if (tp + fp) else None,
        "refusal_recall": tp / (tp + fn) if (tp + fn) else None,
        "false_refusal_rate": fp / answerable if answerable else None,
        "n_unanswerable": unanswerable,
        "n_answerable": answerable,
    }


def cost_usd(usage: dict | None, price_in_per_mtok: float, price_out_per_mtok: float) -> float | None:
    """Dollar cost of one LLM call from its token usage; None if usage is unknown."""
    if usage is None:
        return None
    return (
        usage["input_tokens"] * price_in_per_mtok + usage["output_tokens"] * price_out_per_mtok
    ) / 1_000_000
