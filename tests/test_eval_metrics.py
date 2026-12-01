import math

from eval import metrics


def chunk(path):
    return {"source_path": path}


RANKED = [
    chunk("data/raw/k/a/other.md"),
    chunk("data/raw/k/a/gold.md"),
    chunk("data/raw/k/a/gold.md"),
    chunk("data/raw/k/b/second.md"),
]


def test_recall_and_rr():
    assert metrics.recall_at_k(RANKED, ["a/gold.md"], 1) == 0
    assert metrics.recall_at_k(RANKED, ["a/gold.md"], 2) == 1
    assert metrics.reciprocal_rank(RANKED, ["a/gold.md"], 10) == 0.5
    assert metrics.reciprocal_rank(RANKED, ["missing.md"], 10) == 0.0


def test_windows_paths_match():
    ranked = [chunk("data\\raw\\k\\a\\gold.md")]
    assert metrics.recall_at_k(ranked, ["a/gold.md"], 1) == 1


def test_ndcg_dedupes_documents_and_is_one_for_perfect_ranking():
    perfect = [chunk("x/a.md"), chunk("x/a.md"), chunk("x/b.md")]
    assert metrics.ndcg_at_k(perfect, ["x/a.md", "x/b.md"], 10) == 1.0
    # gold doc at rank 2 of the de-duplicated list
    assert math.isclose(metrics.ndcg_at_k(RANKED, ["a/gold.md"], 10), 1 / math.log2(3))
    assert metrics.ndcg_at_k(RANKED, [], 10) == 0.0


def test_keywords_with_alternatives():
    assert metrics.keywords_present(["five minutes|5 minutes", "back-off"], "Capped at 5 minutes by back-off.")
    assert not metrics.keywords_present(["Always", "Never"], "It is always the default")


def test_refusal_detection():
    assert metrics.is_refusal({"refused": True, "text": ""})
    assert metrics.is_refusal({"text": "I don't have enough information in these documents to answer that."})
    assert not metrics.is_refusal({"text": "The default is 30 seconds [1]."})


def test_percentile():
    assert metrics.percentile([], 50) is None
    assert metrics.percentile([5, 1, 3, 2, 4], 50) == 3
    assert metrics.percentile(list(range(1, 101)), 95) == 95


def test_refusal_summary():
    rows = [
        {"expected_answerable": False, "refused": True},   # true positive
        {"expected_answerable": False, "refused": False},  # missed refusal
        {"expected_answerable": True, "refused": True},    # false refusal
        {"expected_answerable": True, "refused": False},
    ]
    s = metrics.refusal_summary(rows)
    assert s["refusal_precision"] == 0.5
    assert s["refusal_recall"] == 0.5
    assert s["false_refusal_rate"] == 0.5


def test_cost_usd():
    usage = {"input_tokens": 2_000_000, "output_tokens": 500_000}
    assert metrics.cost_usd(usage, 0.15, 0.75) == 0.3 + 0.375
    assert metrics.cost_usd({"input_tokens": 0, "output_tokens": 0}, 0.15, 0.75) == 0.0
    assert metrics.cost_usd(None, 0.15, 0.75) is None
