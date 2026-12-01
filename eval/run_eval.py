"""
Evaluation harness. Measures retrieval and generation separately and
reproduces the progression table: vector-only -> hybrid (BM25 + vector, RRF)
-> hybrid + cross-encoder rerank, plus an ablation table that removes one
component at a time from the full pipeline (BM25, vector search, reranker,
confidence guardrail).

Reproduce from scratch:
    python scripts/fetch_corpus.py          # pinned Kubernetes docs subset
    python -m ingest.pipeline               # parse + chunk
    python -m retrieval.search --build      # embeddings + BM25 index
    python -m eval.validate_testset         # gold labels match the corpus
    python -m eval.run_eval --no-generation # retrieval only, no API key needed
    python -m eval.run_eval                 # full run (needs an LLM key in .env)

Writes eval/results.json (per question) and eval/results.md (tables to paste
into the README). Every stage is scored on the same top-K chunk cutoff so the
stages are comparable.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

from eval import metrics

STAGES = {
    "vector_only": {"use_vector": True, "use_bm25": False, "rerank": False},
    "hybrid": {"use_vector": True, "use_bm25": True, "rerank": False},
    "reranked": {"use_vector": True, "use_bm25": True, "rerank": True},
    # Ablations: the full pipeline with one retriever removed.
    "vector_reranked": {"use_vector": True, "use_bm25": False, "rerank": True},
    "bm25_reranked": {"use_vector": False, "use_bm25": True, "rerank": True},
}
PROGRESSION = ["vector_only", "hybrid", "reranked"]
FULL_STAGE = "reranked"  # the shipped pipeline; the only stage that runs generation
ABLATIONS = [
    ("- BM25", "vector_reranked"),
    ("- vector search", "bm25_reranked"),
    ("- reranker", "hybrid"),
]
SCORE_K = 10  # every stage is ranked and scored on its top-10 chunks


def _load_testset(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))["questions"]


def _ms(seconds: float) -> float:
    return round(seconds * 1000, 1)


def _git_sha() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        )
        return out.stdout.strip()
    except Exception:
        return None


def _with_retry(fn, tries: int = 5) -> dict:
    last_error = None
    for attempt in range(tries):
        try:
            return fn()
        except Exception as exc:  # rate limits, transient API errors
            last_error = exc
            # Free tiers limit tokens per minute, so back off up to a minute.
            time.sleep(min(60, 5 * 2**attempt))
    return {"error": f"{type(last_error).__name__}: {last_error}", "text": "", "refused": False}


def _answer_without_guardrail(question: str, chunks: list[dict], llm_client) -> dict:
    """Same chunks, but always call the LLM, as if CONFIDENCE_THRESHOLD were off."""
    from generation.answer import verify_citations
    from generation.prompts import build_messages

    text = llm_client.complete(build_messages(question, chunks))
    return {
        "text": text,
        "refused": False,
        "usage": getattr(llm_client, "last_usage", None),
        **verify_citations(text, chunks),
    }


def _generation_fields(answer: dict, q: dict, prices: tuple[float, float]) -> dict:
    if "error" in answer:
        return {"error": answer["error"]}
    usage = answer.get("usage")
    cited = answer.get("citations", [])
    fields = {
        "answer": answer["text"],
        "refused": metrics.is_refusal(answer),
        "n_citations": len(cited),
        "hallucinated_citation_ids": answer.get("hallucinated_ids", []),
        "input_tokens": usage["input_tokens"] if usage else None,
        "output_tokens": usage["output_tokens"] if usage else None,
        "cost_usd": metrics.cost_usd(usage, *prices),
    }
    if q["expected_answerable"]:
        gold = q["gold_source_substrings"]
        fields["answer_correct"] = (not fields["refused"]) and metrics.keywords_present(
            q["gold_answer_keywords"], answer["text"]
        )
        fields["cites_gold_doc"] = any(metrics.is_relevant(c, gold) for c in cited)
    return fields


def evaluate_stage(
    stage_name: str,
    questions: list[dict],
    retriever,
    reranker,
    llm_client,
    top_k_retrieval: int,
    generate: bool,
    sleep_s: float,
    prices: tuple[float, float] = (0.0, 0.0),
) -> dict:
    from generation.answer import answer_once

    cfg = STAGES[stage_name]
    has_generation = generate and stage_name == FULL_STAGE
    rows = []
    for q in questions:
        t0 = time.perf_counter()
        candidates = retriever.search(
            q["question"],
            top_k=top_k_retrieval,
            use_vector=cfg["use_vector"],
            use_bm25=cfg["use_bm25"],
        )
        ranked = candidates
        if cfg["rerank"]:
            ranked = reranker.rerank(q["question"], candidates, top_k=SCORE_K)
        retrieval_s = time.perf_counter() - t0

        gold = q["gold_source_substrings"]
        row = {
            "id": q["id"],
            "category": q["category"],
            "expected_answerable": q["expected_answerable"],
            "retrieval_ms": _ms(retrieval_s),
            "top_sources": [
                metrics.normalize_source(c.get("source_path", "")) for c in ranked[:5]
            ],
        }
        if q["expected_answerable"]:
            row.update(
                {
                    "recall_at_5": metrics.recall_at_k(ranked, gold, 5),
                    "recall_at_10": metrics.recall_at_k(ranked, gold, SCORE_K),
                    "rr_at_10": metrics.reciprocal_rank(ranked, gold, SCORE_K),
                    "ndcg_at_10": metrics.ndcg_at_k(ranked, gold, SCORE_K),
                }
            )

        if has_generation:
            t1 = time.perf_counter()
            answer = _with_retry(
                lambda: answer_once(q["question"], retriever, reranker, llm_client)
            )
            total_s = time.perf_counter() - t1
            if sleep_s:
                time.sleep(sleep_s)
            row.update(_generation_fields(answer, q, prices))
            if "error" not in answer:
                row["answer_latency_ms"] = _ms(total_s)
                row["guardrail_refused"] = bool(answer.get("refused"))
            if row.get("guardrail_refused"):
                # Guardrail ablation: only these questions would change with it off.
                chunks = answer["retrieved_chunks"]
                alt = _with_retry(
                    lambda: _answer_without_guardrail(q["question"], chunks, llm_client)
                )
                if sleep_s:
                    time.sleep(sleep_s)
                row["without_guardrail"] = _generation_fields(alt, q, prices)
        rows.append(row)

    return {"summary": _summarize(stage_name, rows, has_generation), "per_question": rows}


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _generation_summary(rows: list[dict]) -> dict:
    done = [r for r in rows if "error" not in r and "answer" in r]
    ans_done = [r for r in done if r["expected_answerable"]]
    cited_rows = [r for r in done if r["n_citations"] > 0 or r["hallucinated_citation_ids"]]
    costed = [r for r in done if r["cost_usd"] is not None]
    return {
        "n_generation_errors": sum(1 for r in rows if "error" in r),
        "answer_correctness": _mean([float(r["answer_correct"]) for r in ans_done]),
        "cites_gold_doc_rate": _mean([float(r["cites_gold_doc"]) for r in ans_done]),
        "citation_error_rate": _mean(
            [float(bool(r["hallucinated_citation_ids"])) for r in cited_rows]
        ),
        # Guardrail refusals cost nothing, so they count in the per-query means.
        "llm_call_rate": _mean([float(bool(r["input_tokens"])) for r in costed]),
        "input_tokens_per_query": _mean([r["input_tokens"] for r in costed]),
        "output_tokens_per_query": _mean([r["output_tokens"] for r in costed]),
        "cost_usd_per_query": _mean([r["cost_usd"] for r in costed]),
        "n_usage_unknown": len(done) - len(costed),
        **metrics.refusal_summary(done),
    }


def _summarize(stage_name: str, rows: list[dict], has_generation: bool) -> dict:
    ans = [r for r in rows if r["expected_answerable"]]
    retr_ms = [r["retrieval_ms"] for r in rows]
    summary = {
        "stage": stage_name,
        "n_questions": len(rows),
        "n_answerable": len(ans),
        "recall_at_5": _mean([r["recall_at_5"] for r in ans]),
        "recall_at_10": _mean([r["recall_at_10"] for r in ans]),
        "mrr_at_10": _mean([r["rr_at_10"] for r in ans]),
        "ndcg_at_10": _mean([r["ndcg_at_10"] for r in ans]),
        "retrieval_ms_p50": metrics.percentile(retr_ms, 50),
        "retrieval_ms_p95": metrics.percentile(retr_ms, 95),
        "by_category_recall_at_5": {
            cat: _mean([r["recall_at_5"] for r in ans if r["category"] == cat])
            for cat in sorted({r["category"] for r in ans})
        },
    }
    if has_generation:
        lat = [r["answer_latency_ms"] for r in rows if "answer_latency_ms" in r]
        summary.update(
            {
                **_generation_summary(rows),
                "answer_latency_ms_p50": metrics.percentile(lat, 50),
                "answer_latency_ms_p95": metrics.percentile(lat, 95),
                "without_guardrail": _generation_summary(
                    [{**r, **r.get("without_guardrail", {})} for r in rows]
                ),
            }
        )
    return summary


def _fmt(v, pct=False, ms=False):
    if v is None:
        return "-"
    if ms:
        return f"{v:.0f}"
    return f"{v:.2f}" if not pct else f"{v * 100:.0f}%"


def _fmt_delta(v, base):
    if v is None or base is None:
        return _fmt(v)
    return f"{v:.2f} ({v - base:+.2f})"


def _fmt_usd(v):
    return "-" if v is None else f"${v:.5f}"


def render_markdown(results: dict, meta: dict) -> str:
    out = [
        f"_{meta['n_questions']} questions ({meta['n_answerable']} answerable, "
        f"{meta['n_unanswerable']} unanswerable) over {meta['n_chunks']} chunks. "
        f"Embeddings `{meta['embedding_model']}`, reranker `{meta['rerank_model']}`. "
        f"Run {meta['date']} at commit `{meta['git_sha']}`._",
        "",
        "**Retrieval** (answerable questions, top-10 chunks, document-level labels)",
        "",
        "| Stage | Recall@5 | Recall@10 | MRR@10 | nDCG@10 | Retrieval p50 (ms) | p95 (ms) |",
        "|---|---|---|---|---|---|---|",
    ]
    for name in [n for n in PROGRESSION if n in results]:
        s = results[name]["summary"]
        out.append(
            f"| {name} | {_fmt(s['recall_at_5'])} | {_fmt(s['recall_at_10'])} | "
            f"{_fmt(s['mrr_at_10'])} | {_fmt(s['ndcg_at_10'])} | "
            f"{_fmt(s['retrieval_ms_p50'], ms=True)} | {_fmt(s['retrieval_ms_p95'], ms=True)} |"
        )

    final = results.get(FULL_STAGE, {}).get("summary", {})
    ablations = [(label, results[name]["summary"]) for label, name in ABLATIONS if name in results]
    if final and ablations:
        out += [
            "",
            "**Ablation: retrieval** (full pipeline minus one component; change vs full in brackets)",
            "",
            "| Variant | Recall@5 | MRR@10 | nDCG@10 | Retrieval p50 (ms) |",
            "|---|---|---|---|---|",
            f"| Full (BM25 + vector + rerank) | {_fmt(final['recall_at_5'])} | "
            f"{_fmt(final['mrr_at_10'])} | {_fmt(final['ndcg_at_10'])} | "
            f"{_fmt(final['retrieval_ms_p50'], ms=True)} |",
        ]
        for label, s in ablations:
            out.append(
                f"| {label} | {_fmt_delta(s['recall_at_5'], final['recall_at_5'])} | "
                f"{_fmt_delta(s['mrr_at_10'], final['mrr_at_10'])} | "
                f"{_fmt_delta(s['ndcg_at_10'], final['ndcg_at_10'])} | "
                f"{_fmt(s['retrieval_ms_p50'], ms=True)} |"
            )

    if "answer_correctness" in final:
        prices = f"${meta['price_input_per_mtok']:g} / ${meta['price_output_per_mtok']:g} per 1M input / output tokens"
        out += [
            "",
            f"**Generation** (stage `{FULL_STAGE}`, model `{meta['llm_model']}`, priced at {prices})",
            "",
            "| Metric | Value |",
            "|---|---|",
            f"| Answer correctness (keyword match, answerable) | {_fmt(final['answer_correctness'], pct=True)} |",
            f"| Answers citing a gold document | {_fmt(final['cites_gold_doc_rate'], pct=True)} |",
            f"| Citation error rate (cites a chunk that was not sent) | {_fmt(final['citation_error_rate'], pct=True)} |",
            f"| Refusal precision | {_fmt(final['refusal_precision'], pct=True)} |",
            f"| Refusal recall (unanswerable questions refused) | {_fmt(final['refusal_recall'], pct=True)} |",
            f"| False refusal rate (answerable questions refused) | {_fmt(final['false_refusal_rate'], pct=True)} |",
            f"| End-to-end latency p50 / p95 (ms) | {_fmt(final['answer_latency_ms_p50'], ms=True)} / {_fmt(final['answer_latency_ms_p95'], ms=True)} |",
            f"| Tokens per query, input / output | {_fmt(final['input_tokens_per_query'], ms=True)} / {_fmt(final['output_tokens_per_query'], ms=True)} |",
            f"| Cost per query | {_fmt_usd(final['cost_usd_per_query'])} |",
            f"| Generation errors | {final['n_generation_errors']} |",
        ]
        alt = final["without_guardrail"]
        out += [
            "",
            "**Ablation: confidence guardrail** (same retrieved chunks; questions the guardrail "
            "refused are re-asked with the LLM)",
            "",
            "| Variant | Correctness | Refusal precision | Refusal recall | False refusals | "
            "Citation errors | LLM calls | Cost per query |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for label, s in [("Full (with guardrail)", final), ("- guardrail", alt)]:
            out.append(
                f"| {label} | {_fmt(s['answer_correctness'], pct=True)} | "
                f"{_fmt(s['refusal_precision'], pct=True)} | {_fmt(s['refusal_recall'], pct=True)} | "
                f"{_fmt(s['false_refusal_rate'], pct=True)} | {_fmt(s['citation_error_rate'], pct=True)} | "
                f"{_fmt(s['llm_call_rate'], pct=True)} | {_fmt_usd(s['cost_usd_per_query'])} |"
            )
    return "\n".join(out) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--testset", default="eval/testset.json")
    parser.add_argument("--stage", choices=list(STAGES) + ["all"], default="all")
    parser.add_argument("--top-k-retrieval", type=int, default=25)
    parser.add_argument("--out", default="eval/results.json")
    parser.add_argument("--md-out", default="eval/results.md")
    parser.add_argument("--no-generation", action="store_true", help="retrieval metrics only; no LLM key needed")
    parser.add_argument("--limit", type=int, default=0, help="only the first N questions (smoke test)")
    parser.add_argument("--sleep", type=float, default=0.0, help="seconds to wait between LLM calls (rate limits)")
    args = parser.parse_args()

    import config
    from generation.llm_client import get_llm_client
    from retrieval.rerank import get_reranker
    from retrieval.search import HybridRetriever

    questions = _load_testset(Path(args.testset))
    if args.limit:
        questions = questions[: args.limit]
    stages = list(STAGES) if args.stage == "all" else [args.stage]

    retriever = HybridRetriever()
    reranker = get_reranker()
    generate = not args.no_generation
    llm_client = get_llm_client() if generate else None
    prices = (config.LLM_PRICE_INPUT_PER_MTOK, config.LLM_PRICE_OUTPUT_PER_MTOK)

    results = {}
    for name in stages:
        print(f"Running stage: {name} ...")
        results[name] = evaluate_stage(
            name, questions, retriever, reranker, llm_client,
            args.top_k_retrieval, generate, args.sleep, prices,
        )

    meta = {
        "date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "git_sha": _git_sha(),
        "n_questions": len(questions),
        "n_answerable": sum(q["expected_answerable"] for q in questions),
        "n_unanswerable": sum(not q["expected_answerable"] for q in questions),
        "n_chunks": len(retriever._bm25_ids),
        "embedding_model": config.LOCAL_EMBEDDING_MODEL,
        "rerank_model": config.LOCAL_RERANK_MODEL,
        "llm_model": config.GROQ_MODEL if config.LLM_PROVIDER == "groq" else config.LLM_PROVIDER,
        "confidence_threshold": config.CONFIDENCE_THRESHOLD,
        "price_input_per_mtok": prices[0],
        "price_output_per_mtok": prices[1],
    }
    Path(args.out).write_text(
        json.dumps({"meta": meta, "stages": results}, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    md = render_markdown(results, meta)
    Path(args.md_out).write_text(md, encoding="utf-8")
    print(f"Wrote {args.out} and {args.md_out}\n")
    print(md)


if __name__ == "__main__":
    main()
