"""
Check that eval/testset.json is grounded in the corpus it claims to use.

For every question this verifies:
  - each gold source file exists in the corpus
  - answerable questions: every gold keyword (any "|" alternative) appears in
    the gold source files, and the recorded gold_evidence text is present
    verbatim in its file
  - unanswerable questions: none of the `absent_terms` occur anywhere in the
    corpus, so a correct system really has nothing to cite

Run after `python scripts/fetch_corpus.py`:
    python -m eval.validate_testset
Exits non-zero if anything is off, so label errors surface before an eval run.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _norm(text: str) -> str:
    return " ".join(text.lower().split())


def validate(testset: Path, corpus: Path) -> list[str]:
    data = json.loads(testset.read_text(encoding="utf-8"))
    questions = data["questions"]
    files = {p.relative_to(corpus).as_posix(): _norm(p.read_text(encoding="utf-8", errors="ignore"))
             for p in corpus.rglob("*") if p.is_file()}
    whole = " ".join(files.values())
    problems: list[str] = []

    for q in questions:
        qid = q["id"]
        if q["expected_answerable"]:
            texts = []
            for sub in q["gold_source_substrings"]:
                hits = [t for name, t in files.items() if sub in name]
                if not hits:
                    problems.append(f"{qid}: gold source not in corpus: {sub}")
                texts.extend(hits)
            joined = " ".join(texts)
            for kw in q["gold_answer_keywords"]:
                if not any(_norm(alt) in joined for alt in kw.split("|")):
                    problems.append(f"{qid}: keyword '{kw}' not found in gold source")
            for ev in q.get("gold_evidence", []):
                text = files.get(ev["file"])
                if text is None or _norm(ev["text"]) not in text:
                    problems.append(f"{qid}: evidence not found verbatim in {ev['file']}")
        else:
            for term in q.get("absent_terms", []):
                if _norm(term) in whole:
                    problems.append(f"{qid}: absent term '{term}' occurs in the corpus")
    return problems


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--testset", default="eval/testset.json")
    parser.add_argument("--corpus", default="data/raw/kubernetes-docs")
    args = parser.parse_args()
    problems = validate(Path(args.testset), Path(args.corpus))
    for p in problems:
        print("PROBLEM:", p)
    print(f"{len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
