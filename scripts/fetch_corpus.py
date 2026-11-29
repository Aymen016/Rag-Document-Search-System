"""
Download the exact evaluation corpus into data/raw/kubernetes-docs/.

The gold questions in eval/testset.json are written against specific pages of
the Kubernetes docs at a pinned commit, so anyone can recreate the same corpus
and reproduce the published numbers.

Usage:
    python scripts/fetch_corpus.py              # needs git on PATH
    python scripts/fetch_corpus.py --dest data/raw/kubernetes-docs
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = "https://github.com/kubernetes/website.git"
COMMIT = "ebc3c45d591d260fa98b9ba89def337d8a8cd672"
DOCS_PREFIX = "content/en/docs"
MANIFEST = Path(__file__).resolve().parent.parent / "eval" / "corpus_manifest.txt"


def _run(args: list[str], cwd: Path) -> None:
    subprocess.run(args, cwd=cwd, check=True, stdout=subprocess.DEVNULL)


def _manifest_paths() -> list[str]:
    lines = MANIFEST.read_text(encoding="utf-8").splitlines()
    return [ln.strip() for ln in lines if ln.strip() and not ln.startswith("#")]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dest", default="data/raw/kubernetes-docs")
    args = parser.parse_args()

    paths = _manifest_paths()
    dest = Path(args.dest)

    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        _run(["git", "init", "-q"], work)
        _run(["git", "remote", "add", "origin", REPO], work)
        _run(["git", "config", "core.sparseCheckout", "true"], work)
        sparse = work / ".git" / "info" / "sparse-checkout"
        sparse.write_text(
            "\n".join(f"/{DOCS_PREFIX}/{p}" for p in paths) + "\n", encoding="utf-8"
        )
        _run(["git", "fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", COMMIT], work)
        _run(["git", "checkout", "-q", "FETCH_HEAD"], work)

        missing = []
        for rel in paths:
            src = work / DOCS_PREFIX / rel
            if not src.is_file():
                missing.append(rel)
                continue
            out = dest / rel
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, out)

    if missing:
        print("Missing from the pinned commit:", *missing, sep="\n  ", file=sys.stderr)
        return 1
    print(f"Fetched {len(paths)} files into {dest} (kubernetes/website@{COMMIT[:8]})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
