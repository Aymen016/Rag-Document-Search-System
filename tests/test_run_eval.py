from eval import run_eval


def gen_row(answerable, refused, guardrail=False, tokens=(1000, 200), alt=None):
    row = {
        "expected_answerable": answerable,
        "answer": "text",
        "refused": refused,
        "n_citations": 0 if refused else 1,
        "hallucinated_citation_ids": [],
        "input_tokens": 0 if guardrail else tokens[0],
        "output_tokens": 0 if guardrail else tokens[1],
        "cost_usd": 0.0 if guardrail else 0.001,
        "guardrail_refused": guardrail,
    }
    if answerable:
        row.update({"answer_correct": not refused, "cites_gold_doc": not refused})
    if alt is not None:
        row["without_guardrail"] = alt
    return row


def test_guardrail_refusals_are_free_and_count_in_cost_per_query():
    rows = [gen_row(True, False), gen_row(False, True, guardrail=True)]
    s = run_eval._generation_summary(rows)
    assert s["llm_call_rate"] == 0.5
    assert s["cost_usd_per_query"] == 0.0005
    assert s["input_tokens_per_query"] == 500


def test_without_guardrail_uses_reasked_answer():
    # Unanswerable question: guardrail refused it, but with the guardrail off
    # the model answered anyway, so refusal recall drops.
    alt = {k: v for k, v in gen_row(False, False).items() if k != "guardrail_refused"}
    rows = [gen_row(True, False), gen_row(False, True, guardrail=True, alt=alt)]
    merged = run_eval._generation_summary([{**r, **r.get("without_guardrail", {})} for r in rows])
    assert run_eval._generation_summary(rows)["refusal_recall"] == 1.0
    assert merged["refusal_recall"] == 0.0
    assert merged["llm_call_rate"] == 1.0


def test_render_markdown_includes_ablation_tables():
    retrieval = {
        "recall_at_5": 0.8, "recall_at_10": 0.9, "mrr_at_10": 0.7, "ndcg_at_10": 0.75,
        "retrieval_ms_p50": 10.0, "retrieval_ms_p95": 20.0,
    }
    rows = [gen_row(True, False), gen_row(False, True, guardrail=True)]
    full = {
        **retrieval,
        **run_eval._generation_summary(rows),
        "answer_latency_ms_p50": 900.0,
        "answer_latency_ms_p95": 1500.0,
        "without_guardrail": run_eval._generation_summary(rows),
    }
    results = {name: {"summary": dict(retrieval)} for name in run_eval.STAGES}
    results["reranked"] = {"summary": full}
    results["hybrid"]["summary"]["recall_at_5"] = 0.7
    meta = {
        "n_questions": 2, "n_answerable": 1, "n_unanswerable": 1, "n_chunks": 10,
        "embedding_model": "e", "rerank_model": "r", "date": "2026-01-01", "git_sha": "abc",
        "llm_model": "m", "price_input_per_mtok": 0.15, "price_output_per_mtok": 0.75,
    }
    md = run_eval.render_markdown(results, meta)
    assert "| - reranker | 0.70 (-0.10) |" in md
    assert "Ablation: confidence guardrail" in md
    assert "| Cost per query | $0.00050 |" in md
