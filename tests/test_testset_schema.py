"""The committed gold set must keep its promised shape (no corpus needed)."""
import json
from pathlib import Path

QUESTIONS = json.loads(
    (Path(__file__).resolve().parent.parent / "eval" / "testset.json").read_text(encoding="utf-8")
)["questions"]
CATEGORIES = {"simple_factual", "table_or_code", "multi_hop", "ambiguous", "unanswerable"}


def test_size_and_unanswerable_share():
    unanswerable = [q for q in QUESTIONS if not q["expected_answerable"]]
    assert len(QUESTIONS) >= 100
    assert 15 <= len(unanswerable) <= 20


def test_ids_unique_and_categories_valid():
    ids = [q["id"] for q in QUESTIONS]
    assert len(ids) == len(set(ids))
    assert {q["category"] for q in QUESTIONS} <= CATEGORIES


def test_answerable_questions_have_labels():
    for q in QUESTIONS:
        if q["expected_answerable"]:
            assert q["gold_source_substrings"], q["id"]
            assert q["gold_answer_keywords"], q["id"]
            assert q["gold_evidence"], q["id"]
        else:
            assert q["gold_source_substrings"] == [], q["id"]
            assert q["absent_terms"], q["id"]


def test_no_duplicate_questions():
    texts = [q["question"] for q in QUESTIONS]
    assert len(texts) == len(set(texts))
