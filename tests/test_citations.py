"""Citation parsing and verification: the guardrail against invented sources."""
from generation.answer import _top_score, extract_cited_ids, verify_citations


CHUNKS = [
    {"doc_title": "Deploy", "section_path": "Install", "source_path": "a.md", "page_number": None, "text": "one"},
    {"doc_title": "Deploy", "section_path": "Rollback", "source_path": "a.md", "page_number": 3, "text": "two"},
]


def test_extract_cited_ids_dedupes_and_sorts():
    assert extract_cited_ids("See [3] and [1], also [1].") == [1, 3]


def test_extract_cited_ids_accepts_alternate_model_format():
    assert extract_cited_ids("Answer text 【4†L23-L27】 done") == [4]


def test_extract_cited_ids_returns_empty_when_no_citations():
    assert extract_cited_ids("No sources here.") == []


def test_verify_citations_separates_valid_from_hallucinated():
    result = verify_citations("Use rollback [2]. Also see [7].", CHUNKS)
    assert [c["id"] for c in result["citations"]] == [2]
    assert result["citations"][0]["section_path"] == "Rollback"
    assert result["citations"][0]["page_number"] == 3
    assert result["hallucinated_ids"] == [7]


def test_verify_citations_with_no_chunks_marks_everything_hallucinated():
    result = verify_citations("Claim [1].", [])
    assert result["citations"] == []
    assert result["hallucinated_ids"] == [1]


def test_top_score_prefers_rerank_score_then_fused_score():
    assert _top_score([]) == 0.0
    assert _top_score([{"fused_score": 0.2}]) == 0.2
    assert _top_score([{"fused_score": 0.2, "rerank_score": 0.9}]) == 0.9
