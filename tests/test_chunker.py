"""Chunker rules: section paths, atomic code/table blocks, overlap, ordering.

Pure functions only: no models, no vector store, no network.
"""
from ingest.chunker import chunk_document, estimate_tokens
from ingest.loaders import Document


def make_doc(text: str, title: str = "Guide") -> Document:
    return Document(text=text, source_path="docs/guide.md", doc_title=title, metadata={"format": "md"})


def test_estimate_tokens_is_at_least_one():
    assert estimate_tokens("") == 1
    assert estimate_tokens("a" * 40) == 10


def test_section_path_drops_repeated_title_and_prefixes_chunk_text():
    doc = make_doc("# Guide\n\n## Install\n\nRun the installer.\n")
    chunks = chunk_document(doc)
    assert len(chunks) == 1
    assert chunks[0].section_path == "Install"
    assert chunks[0].text.startswith("Guide > Install\n\n")
    assert "Run the installer." in chunks[0].text


def test_nested_headings_build_a_path():
    doc = make_doc("# Guide\n\n## Setup\n\n### Linux\n\nUse apt.\n")
    chunks = chunk_document(doc)
    assert chunks[0].section_path == "Setup > Linux"


def test_document_without_headings_is_one_root_section():
    chunks = chunk_document(make_doc("Just some text with no headings."))
    assert len(chunks) == 1
    assert chunks[0].section_path == "(root)"


def test_oversized_code_block_is_never_split():
    code = "\n".join(["value = 1"] * 30)
    doc = make_doc(f"# T\n\nIntro text.\n\n```python\n{code}\n```\n", title="T")
    chunks = chunk_document(doc, max_tokens=20)
    code_chunks = [c for c in chunks if c.content_type == "code"]
    assert len(code_chunks) == 1
    assert code_chunks[0].text.count("value = 1") == 30
    assert "```python" in code_chunks[0].text


def test_oversized_table_is_never_split():
    rows = "\n".join(["| a | b |"] * 40)
    doc = make_doc(f"# T\n\nIntro text.\n\n{rows}\n", title="T")
    chunks = chunk_document(doc, max_tokens=20)
    table_chunks = [c for c in chunks if c.content_type == "table"]
    assert len(table_chunks) == 1
    assert table_chunks[0].text.count("| a | b |") == 40


def test_headings_inside_code_fences_are_not_treated_as_headings():
    doc = make_doc("# Guide\n\n## Real\n\n```bash\n# just a comment\necho hi\n```\n")
    chunks = chunk_document(doc)
    assert [c.section_path for c in chunks] == ["Real"]


def test_long_prose_splits_with_sequential_indexes_and_overlap():
    paragraphs = [f"paragraph-{i:02d}".ljust(40, ".") for i in range(25)]
    doc = make_doc("# Guide\n\n## Body\n\n" + "\n\n".join(paragraphs) + "\n")
    chunks = chunk_document(doc, max_tokens=100, overlap_ratio=0.3)

    assert len(chunks) >= 2
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    # the tail of one chunk is carried into the start of the next
    assert "paragraph-09" in chunks[0].text
    assert "paragraph-09" in chunks[1].text
    # and nothing is lost
    joined = "\n".join(c.text for c in chunks)
    for p in paragraphs:
        assert p[:12] in joined
