"""Unit tests for the corpus title filter used by Deep/Corpus retrieval."""

from backend.vector_store import DEEP_K, DEFAULT_K, resolve_k, title_filter


def test_no_titles_means_no_filter():
    assert title_filter([]) is None
    assert title_filter(None) is None


def test_filter_matches_on_metadata_title():
    built = title_filter(["Attention Is All You Need"])
    assert built is not None
    condition = built.must[0]
    assert condition.key == "metadata.title"
    assert condition.match.any == ["Attention Is All You Need"]


def test_filter_accepts_several_titles():
    built = title_filter(["A", "B", "C"])
    assert built.must[0].match.any == ["A", "B", "C"]


def test_blank_titles_are_ignored():
    assert title_filter(["   ", ""]) is None
    assert title_filter(["A", "  "]).must[0].match.any == ["A"]


def test_deep_mode_retrieves_more_than_normal():
    assert resolve_k(deep=True) == DEEP_K
    assert resolve_k(deep=False) == DEFAULT_K
    assert DEEP_K > DEFAULT_K


def test_requested_k_is_honoured_when_not_deep():
    assert resolve_k(deep=False, requested=6) == 6


def test_deep_overrides_a_smaller_requested_k():
    assert resolve_k(deep=True, requested=2) == DEEP_K


def test_k_is_capped_to_avoid_runaway_requests():
    assert resolve_k(deep=False, requested=10_000) <= 50
