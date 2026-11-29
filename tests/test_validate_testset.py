import json

from eval.validate_testset import validate


def _write(tmp_path, questions):
    corpus = tmp_path / "corpus"
    (corpus / "a").mkdir(parents=True)
    (corpus / "a" / "doc.md").write_text("The default is Always. Kubernetes only.", encoding="utf-8")
    ts = tmp_path / "t.json"
    ts.write_text(json.dumps({"questions": questions}), encoding="utf-8")
    return ts, corpus


def _q(**kw):
    base = {"id": "q", "question": "x", "expected_answerable": True,
            "gold_source_substrings": ["a/doc.md"], "gold_answer_keywords": ["Always"],
            "gold_evidence": [{"file": "a/doc.md", "text": "The default is Always."}]}
    base.update(kw)
    return base


def test_valid_set_passes(tmp_path):
    ts, corpus = _write(tmp_path, [_q(), _q(id="u", expected_answerable=False,
                                           gold_source_substrings=[], gold_answer_keywords=[],
                                           gold_evidence=[], absent_terms=["Istio"])])
    assert validate(ts, corpus) == []


def test_bad_labels_are_reported(tmp_path):
    ts, corpus = _write(tmp_path, [
        _q(id="missing_file", gold_source_substrings=["a/nope.md"]),
        _q(id="bad_kw", gold_answer_keywords=["Never"]),
        _q(id="bad_ev", gold_evidence=[{"file": "a/doc.md", "text": "not in doc"}]),
        _q(id="leak", expected_answerable=False, gold_source_substrings=[],
           gold_answer_keywords=[], gold_evidence=[], absent_terms=["Kubernetes"]),
    ])
    problems = " ".join(validate(ts, corpus))
    for qid in ("missing_file", "bad_kw", "bad_ev", "leak"):
        assert qid in problems
