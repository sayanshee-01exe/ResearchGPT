"""backend/chunking.py on synthetic papers: what is removed (running
headers/footers, TOC blocks), what must survive byte-for-byte (body text,
tables, equations, dates, bibliography), and the section/page metadata."""

import logging

import pytest
from langchain_core.documents import Document

from backend import chunking
from backend.chunking import is_heading, section_kind, split_pdf_pages
from backend.paper_loader import _splitter

HEADER = "Openfoo Research Report - Confidential"
TABLE = (
    "Model        Accuracy    F1      Latency\n"
    "Baseline     0.81        0.79    120\n"
    "Ours         0.87        0.85    135\n"
    "Ours+RL      0.89        0.88    150"
)
TOC = (
    "Table of Contents\n"
    "1 Introduction .......... 1\n"
    "2 Method .......... 2\n"
    "2.1 Model Architecture .......... 2\n"
    "3 Results .......... 3\n"
    "4 Limitations .......... 4"
)
BIBLIOGRAPHY = (
    "References\n"
    "[1] A. Smith, B. Jones, and C. Lee. Deep things. In NeurIPS, 2020.\n"
    "[2] D. Park. Shallow things revisited. arXiv preprint arXiv:2101.00001, 2021.\n"
    "[3] E. Kim and F. Wu. Tools for agents. In ACL, pages 1-12, 2024."
)
PAGE_BODIES = [
    "Openfoo Research Report\nReport Date: January 31, 2026\nVersion 1.2\n" + TOC + "\n"
    "1 Introduction\nOpenfoo is an agent framework that runs on local hardware.\n"
    "The Introduction of plugins is discussed in References to earlier work.",
    "2 Method\n2.1 Model Architecture\nThe gateway routes every request through a planner.\n"
    "Table 1: main results.\n" + TABLE + "\nThe planner stage continues on the next page",
    "and finishes with a verifier.\n3 Results\nAccuracy rose from 0.81 to 0.89 on the 2025 suite.\n"
    "L = E[r] - 0.1 KL(p || q)    (3)",
    "4 Limitations\nThe framework stores credentials in plaintext and has no sandbox.\n"
    "Future Work is planned for the 2027 release.\n" + BIBLIOGRAPHY,
]
N = len(PAGE_BODIES)
REMOVED = {HEADER, *TOC.splitlines(), *(f"Page {i + 1} of {N}" for i in range(N))}


def pdf_pages(bodies, header=HEADER, meta=None):
    n = len(bodies)
    return [
        Document(
            page_content="\n".join(([header] if header else []) + [body] + ([f"Page {i + 1} of {n}"] if header else [])),
            metadata={"source": "/tmp/x.pdf", "file_path": "/tmp/x.pdf", "page": i, "total_pages": n,
                      "title": "PDF metadata title", **(meta or {})},
        )
        for i, body in enumerate(bodies)
    ]


def split(pages):
    return split_pdf_pages(pages, _splitter)


@pytest.fixture
def paper():
    return split(pdf_pages(PAGE_BODIES))


def joined(chunks):
    return "\n".join(c.page_content for c in chunks)


def by_section(chunks, name):
    return [c for c in chunks if c.metadata.get("section") == name]


# ── Content preservation ─────────────────────────────────────────────────────

def test_every_body_line_survives_cleaning(paper):
    chunks, stats = paper
    text = joined(chunks)
    expected = [line for body in PAGE_BODIES for line in body.splitlines() if line not in REMOVED]
    missing = [line for line in expected if line not in text]
    assert not missing
    assert stats.running_lines_removed == 2 * N
    assert stats.toc_lines_removed == len(TOC.splitlines())


def test_tables_equations_dates_and_bibliography_survive_byte_for_byte(paper):
    text = joined(paper[0])
    assert TABLE in text
    assert "L = E[r] - 0.1 KL(p || q)    (3)" in text
    assert "Report Date: January 31, 2026" in text
    assert BIBLIOGRAPHY in text


def test_words_like_introduction_and_references_in_body_text_are_kept(paper):
    assert "The Introduction of plugins is discussed in References to earlier work." in joined(paper[0])


# ── Running headers and footers ──────────────────────────────────────────────

def test_running_header_and_footer_are_removed(paper):
    text = joined(paper[0])
    assert HEADER not in text
    assert "Page 2 of 4" not in text


def test_two_page_document_keeps_its_header():
    chunks, stats = split(pdf_pages(PAGE_BODIES[:2]))
    assert stats.running_lines_removed == 0
    assert HEADER in joined(chunks)


def test_only_page_edges_can_be_running_lines():
    """A sentence repeated mid-page on every page is body text."""
    words = ["Alpha", "Beta", "Gamma", "Delta"]
    bodies = [f"{i + 1} {w} Section\n{w} opens.\nWe repeat this sentence.\nMiddle of {w}.\n{w} closes." for i, w in enumerate(words)]
    chunks, stats = split(pdf_pages(bodies, header=None))
    assert stats.running_lines_removed == 0
    assert joined(chunks).count("We repeat this sentence.") == 4


# ── Table of contents ────────────────────────────────────────────────────────

def test_toc_block_and_its_title_are_removed(paper):
    text = joined(paper[0])
    assert ".........." not in text
    assert "Table of Contents" not in text


def test_a_single_dot_leader_line_is_kept():
    body = "1 Introduction\nSee the appendix for proofs .......... 4\nMore body text here."
    chunks, stats = split(pdf_pages([body, "2 Method\nText.", "3 Results\nText."], header=None))
    assert stats.toc_lines_removed == 0
    assert "See the appendix for proofs .......... 4" in joined(chunks)


def test_wide_spacing_toc_is_removed_when_pages_increase():
    toc = "1 Introduction     1\n2 Related Work     2\n3 Method     3"
    chunks, stats = split(pdf_pages([toc + "\n1 Introduction\nBody one.", "2 Method\nBody.", "3 Results\nBody."], header=None))
    assert stats.toc_lines_removed == 3
    assert "Related Work     2" not in joined(chunks)


def test_wide_spacing_lines_with_decreasing_numbers_are_kept():
    lines = "Introduction     3\nMethod     2\nResults     1"
    chunks, stats = split(pdf_pages(["1 Introduction\n" + lines, "2 Method\nx y.", "3 Results\nx y."], header=None))
    assert stats.toc_lines_removed == 0
    assert lines in joined(chunks)


@pytest.mark.parametrize("table", [
    TABLE,
    # One numeric column, increasing, but beyond the page count.
    "Model     Params\nSmall     125\nMedium     350\nLarge     760",
    # One numeric column within the page count, but with decimals.
    "Run     Loss\nA     1.5\nB     2.5\nC     3.5",
    # Last column small and increasing like page numbers, but the rows hold other numbers.
    "Setting     Acc     Seeds\nSmall     0.81     1\nMedium     0.85     2\nLarge     0.90     3",
])
def test_numeric_results_tables_are_never_a_toc(table):
    chunks, stats = split(pdf_pages(["1 Results\n" + table + "\nThat is all.", "2 Method\nx y.", "3 More\nx y."], header=None))
    assert stats.toc_lines_removed == 0
    assert table in joined(chunks)


def test_bibliography_is_not_classed_as_toc(paper):
    assert BIBLIOGRAPHY in joined(paper[0])


# ── Headings ─────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("line", [
    "1 Introduction", "2.1 Model Architecture", "IV. EXPERIMENTS", "A.1 Additional Proofs",
    "LIMITATIONS AND FUTURE WORK", "Future Work", "2. Related Work", "5 Conclusion",
    "3.2 Training the Policy",
])
def test_headings(line):
    assert is_heading(line)


@pytest.mark.parametrize("line", [
    "1 Baseline 0.81 0.79",            # numeric table row
    "2 Ours 0.87",                     # numeric table row
    "(3)",                             # equation label
    "L = E[r] - 0.1 KL (3)",           # equation
    "1. Train the model on the data",  # list item
    "1) Collect the data",             # list item
    "- Introduction of new tools",     # bullet
    "3: for t = 1 to T do",            # algorithm step
    "4 end for",                       # algorithm step
    "7 return the policy",             # algorithm step
    "[12] A. Smith, B. Jones, and C. Lee. Deep things. NeurIPS, 2020.",
    "12. Smith, J., Doe, A. Deep learning. Nature, 2015.",
    "Report Date: January 31, 2026",
    "Openfoo Research Report",         # Title Case but unnumbered and not a known name
    "The model is trained end to end.",
    "1 GPT-4 Baseline",                # holds a number
    "3 Large Model 0.91 0.88",         # numeric table row with a two-word label
    "3.4 Architecture",                # a single word after the number (not a known name)
])
def test_never_headings(line):
    assert not is_heading(line)


def test_heading_stays_with_its_content(paper):
    chunks, _ = paper
    limitations = by_section(chunks, "4 Limitations")
    assert limitations and limitations[0].page_content.startswith("4 Limitations\nThe framework stores credentials")
    assert not [c for c in chunks if is_heading(c.page_content.strip())]


def test_empty_parent_heading_is_carried_into_its_child(paper):
    chunks = by_section(paper[0], "2 Method › 2.1 Model Architecture")
    assert chunks and chunks[0].page_content.startswith("2 Method\n2.1 Model Architecture\nThe gateway")
    assert not by_section(paper[0], "2 Method")


def test_a_section_change_splits_a_mixed_topic_page(paper):
    chunks, _ = paper
    results = by_section(chunks, "3 Results")
    assert results and all("plaintext" not in c.page_content for c in results)
    assert all("Accuracy rose" not in c.page_content for c in by_section(chunks, "4 Limitations"))


def test_report_metadata_opens_the_first_section_instead_of_a_fragment(paper):
    chunks, _ = paper
    first = by_section(chunks, "1 Introduction")[0]
    assert first.page_content.startswith("Openfoo Research Report\nReport Date: January 31, 2026\nVersion 1.2\n1 Introduction")
    assert all(c.metadata.get("section") for c in chunks)


def test_long_front_matter_keeps_its_own_unsectioned_chunk():
    front = "Executive overview line. " * 30
    chunks, _ = split(pdf_pages([front + "\n1 Introduction\nBody.", "2 Method\nBody.", "3 Results\nBody."], header=None))
    assert "section" not in chunks[0].metadata and chunks[0].page_content.startswith("Executive")


def test_a_trailing_empty_heading_joins_the_previous_section():
    chunks, _ = split(pdf_pages(["1 Introduction\nBody one.", "2 Method\nBody two.\nAppendix"], header=None))
    assert by_section(chunks, "2 Method")[-1].page_content.endswith("Body two.\nAppendix")
    assert not by_section(chunks, "Appendix")


@pytest.mark.parametrize("headings, kind", [
    (["4 Limitations"], "limitations"),
    (["LIMITATIONS AND FUTURE WORK"], "limitations"),
    (["5 Conclusion and Future Work"], "conclusion"),
    (["6 Future Work"], "future_work"),
    (["3 Results"], "results"),
    (["2 Method", "2.1 Architecture"], "method"),
    (["7 Ablation Study"], "ablation"),
    (["References"], "references"),
    (["2 Background", "2.1 Notation"], "other"),
])
def test_section_kind(headings, kind):
    assert section_kind(headings) == kind


# ── Metadata ─────────────────────────────────────────────────────────────────

def test_page_metadata_follows_a_section_across_pages(paper):
    method = by_section(paper[0], "2 Method › 2.1 Model Architecture")
    assert method[0].metadata["page"] == 1
    assert method[-1].metadata["page_end"] == 2
    assert by_section(paper[0], "4 Limitations")[0].metadata["page"] == 3


def test_doc_id_is_stable_and_content_based(paper):
    ids = {c.metadata["doc_id"] for c in paper[0]}
    assert len(ids) == 1
    assert ids == {c.metadata["doc_id"] for c in split(pdf_pages(PAGE_BODIES))[0]}
    other = split(pdf_pages(PAGE_BODIES[:3] + ["4 Limitations\nDifferent text."]))[0]
    assert {c.metadata["doc_id"] for c in other} != ids


def test_stamped_keys_replace_same_named_pdf_metadata():
    evil = {"section": "Injected", "section_kind": "limitations", "doc_id": "evil",
            "retrieval_score": 0.99, "retrieval_origin": 7, "page_end": 99}
    chunks, _ = split(pdf_pages(PAGE_BODIES, meta=evil))
    for chunk in chunks:
        meta = chunk.metadata
        assert meta["section"] != "Injected" and meta["doc_id"] != "evil" and meta["page_end"] != 99
        assert "retrieval_score" not in meta and "retrieval_origin" not in meta
        assert meta["source"] == "/tmp/x.pdf" and meta["total_pages"] == N


def test_start_index_is_the_offset_in_the_section_text(paper):
    for chunk in paper[0]:
        assert chunk.metadata["start_index"] >= 0
    method = by_section(paper[0], "2 Method › 2.1 Model Architecture")
    assert method[0].metadata["start_index"] == 0


def test_no_headings_falls_back_to_the_old_per_page_split():
    bodies = ["plain prose without any structure. " * 40, "more plain prose on page two. " * 40]
    pages = pdf_pages(bodies, header=None)
    old = _splitter.split_documents(pdf_pages(bodies, header=None))
    new, stats = split(pages)
    assert stats.headings == 0
    assert [(c.page_content, c.metadata["start_index"], c.metadata["page"]) for c in new] == \
        [(c.page_content, c.metadata["start_index"], c.metadata["page"]) for c in old]


def test_empty_input():
    assert split([]) == ([], chunking.ChunkStats())


# ── Old vs new, and logging ──────────────────────────────────────────────────

def test_new_chunking_removes_noise_the_old_split_kept(paper):
    old = _splitter.split_documents(pdf_pages(PAGE_BODIES))
    new, _ = paper

    def noise(chunks):
        return {
            "toc": sum(".........." in c.page_content for c in chunks),
            "header": sum(HEADER in c.page_content for c in chunks),
            "sectioned": sum(bool(c.metadata.get("section")) for c in chunks),
        }

    assert noise(old)["toc"] > 0 and noise(old)["header"] > 0 and noise(old)["sectioned"] == 0
    assert noise(new) == {"toc": 0, "header": 0, "sectioned": len(new)}


def test_ingest_logs_counts_only(caplog):
    with caplog.at_level(logging.INFO, logger="backend.chunking"):
        split(pdf_pages(PAGE_BODIES))
    [record] = [r for r in caplog.records if r.name == "backend.chunking"]
    message = record.getMessage()
    assert "header/footer lines removed" in message and "TOC lines removed" in message
    assert "Openfoo" not in message and "plaintext" not in message


# ── Loader integration (a real PDF, written to tmp_path) ─────────────────────

def test_load_pdf_sections_a_real_pdf(tmp_path):
    import fitz

    from backend.paper_loader import load_pdf

    path = tmp_path / "synthetic paper.pdf"
    pdf = fitz.open()
    for i, body in enumerate(["1 Introduction\nAgents run locally.", "2 Method Overview\nA planner routes requests.",
                              "3 Limitations\nCredentials are stored in plaintext."]):
        pdf.new_page().insert_text((72, 72), f"{HEADER}\n{body}\nPage {i + 1} of 3", fontsize=10)
    pdf.set_metadata({"title": "Metadata Title"})
    pdf.save(path)
    pdf.close()

    chunks = load_pdf(str(path))
    assert [c.metadata["section"] for c in chunks] == ["1 Introduction", "2 Method Overview", "3 Limitations"]
    assert [c.metadata["page"] for c in chunks] == [0, 1, 2]
    assert chunks[2].metadata["section_kind"] == "limitations"
    assert all(c.metadata["title"] == "synthetic paper" for c in chunks)  # titles unchanged in P2a-1
    assert HEADER not in joined(chunks) and "Credentials are stored in plaintext." in joined(chunks)
