"""Skill selection must be deterministic, rule-based and capped."""

from backend.memory.skills import MAX_SKILLS, SKILLS, parse_skill, select_skills


def names(skills):
    return [s.name for s in skills]


def test_all_four_skills_load_with_front_matter():
    by_name = {s.name: s for s in SKILLS}
    assert set(by_name) == {
        "answer_research_question", "compare_papers", "literature_review", "explain_concept",
    }
    assert by_name["answer_research_question"].routes == ("retrieve",)
    assert by_name["explain_concept"].routes == ("direct_answer",)
    assert "versus" in by_name["compare_papers"].keywords
    assert all(10 <= len(s.body.splitlines()) <= 25 for s in SKILLS)


def test_route_match_comes_before_keyword_match():
    assert names(select_skills("direct_answer", "What is the difference between SGD and Adam?")) == [
        "explain_concept", "compare_papers",
    ]


def test_capped_at_two_even_when_more_match():
    query = "Compare these papers vs the survey of related work"
    chosen = select_skills("retrieve", query)
    assert len(chosen) == MAX_SKILLS
    assert names(chosen) == ["answer_research_question", "compare_papers"]


def test_selection_is_deterministic():
    query = "literature review of diffusion models versus GANs"
    first = names(select_skills("verify_claim", query))
    assert all(names(select_skills("verify_claim", query)) == first for _ in range(20))
    assert first == ["compare_papers", "literature_review"]


def test_no_match_returns_nothing():
    assert select_skills("verify_claim", "Is this claim still true?") == []
    assert select_skills(None, "") == []


def test_keyword_needs_a_word_boundary():
    # "vs" must not fire inside an unrelated word.
    assert select_skills("verify_claim", "canvas of results") == []


def test_parse_skill():
    skill = parse_skill("---\nname: x\ndescription: d\nroutes: [retrieve]\nkeywords: [a, b c]\n---\nline 1\nline 2\n")
    assert (skill.name, skill.routes, skill.keywords, skill.body) == ("x", ("retrieve",), ("a", "b c"), "line 1\nline 2")
