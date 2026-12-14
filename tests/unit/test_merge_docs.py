"""Retrieved chunks must not accumulate duplicates.

The agent retrieves more than once per turn, so appending blindly fed the same
chunk to the answer prompt repeatedly and the model echoed whole paragraphs.
"""

from langchain_core.documents import Document

from backend.rag_graph import merge_docs


def chunk(text, title="Paper A", start=0):
    # Real chunks carry their file's source; without one, identity is unknown.
    return Document(page_content=text, metadata={"title": title, "start_index": start, "source": f"/up/{title}.pdf"})


def test_identical_chunks_are_not_added_twice():
    a = chunk("the methodology is hybrid planning")
    assert len(merge_docs([a], [chunk("the methodology is hybrid planning")])) == 1


def test_new_chunks_are_appended():
    merged = merge_docs([chunk("first", start=0)], [chunk("second", start=1)])
    assert [d.page_content for d in merged] == ["first", "second"]


def test_same_text_from_different_papers_is_kept():
    merged = merge_docs([chunk("shared sentence", title="A")], [chunk("shared sentence", title="B")])
    assert len(merged) == 2


def test_same_text_at_different_offsets_is_kept():
    merged = merge_docs([chunk("repeated", start=0)], [chunk("repeated", start=900)])
    assert len(merged) == 2


def test_order_is_preserved():
    merged = merge_docs(
        [chunk("one", start=0), chunk("two", start=1)],
        [chunk("two", start=1), chunk("three", start=2)],
    )
    assert [d.page_content for d in merged] == ["one", "two", "three"]


def test_duplicates_within_a_single_batch_are_collapsed():
    merged = merge_docs([], [chunk("dupe"), chunk("dupe"), chunk("other", start=1)])
    assert len(merged) == 2


def test_empty_inputs_are_safe():
    assert merge_docs(None, None) == []
    assert len(merge_docs(None, [chunk("x")])) == 1
    assert len(merge_docs([chunk("x")], None)) == 1
