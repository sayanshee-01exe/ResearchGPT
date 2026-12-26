"""The scripted conversation (tests/conversation_script.py) through the real
graph, with fake models and an in-memory keyword search over the fixture
paper's real chunks.

The fakes write only from what reaches them: the answer model echoes the
<referenced_item> or the top document, recall answers from the history and
summary it is sent, and the summary keeps a few words per turn. So a keyword
in an answer shows the right text reached the prompt. The fake search agent
behaves like the real bug: unless forced, it answers without a tool.
"""

import re
import uuid

import pytest
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from backend import context, memory, paper_loader, rag_graph
from backend.guardrails.output import UNCITED_NOTE
from backend.models import RelevancyDecision, RouterDecision
from tests.conversation_script import PAPER, PAPER_TITLE, check, first_line, run_conversation, table

STOP = {"what", "which", "does", "this", "that", "with", "paper", "explain", "simpler", "words",
        "about", "tell", "they", "their", "from", "have", "used", "detail", "first", "second",
        "start", "authors", "said", "there", "into"}


def keywords(text: str) -> set[str]:
    return {w.rstrip("s") for w in re.findall(r"[a-z0-9-]+", text.lower()) if len(w) > 3 and w not in STOP}


@pytest.fixture
def chunks(tmp_path):
    path = tmp_path / f"{PAPER_TITLE}.md"
    path.write_text(PAPER)
    return paper_loader.load_document(str(path))


class Search:
    """vs_search: chunks ranked by shared keywords with the query."""

    def __init__(self, chunks):
        self.chunks, self.queries = chunks, []

    def __call__(self, query, session_id, user_id, k=4, titles=None):
        self.queries.append(query)
        wanted = keywords(query)
        scored = [(len(wanted & keywords(c.page_content)), i) for i, c in enumerate(self.chunks)]
        # Like similarity search: always the k best, even with nothing shared.
        best = [self.chunks[i] for _, i in sorted(scored, key=lambda s: (-s[0], s[1]))][:k]
        # One score for all: the keyword ranking above is the test's relevance.
        return [Document(page_content=c.page_content, metadata={**c.metadata, "retrieval_score": 0.9}) for c in best]


class RequiredAgent:
    """retrieval_llm_required: searches for the user's current words."""

    def invoke(self, messages):
        query = next(m.content for m in reversed(messages) if isinstance(m, HumanMessage))
        return AIMessage(content="", tool_calls=[
            {"name": "retrieve_from_vectorstore", "args": {"query": query, "k": 3}, "id": uuid.uuid4().hex}])


class AutoAgent:
    """retrieval_llm: like the real agent on "auto", answers without a tool."""

    def invoke(self, messages):
        return AIMessage(content="FooNet is a model; that should answer it.")


def _document_bodies(prompt: str) -> list[str]:
    return re.findall(r"<document [^>]*>\n(.*?)\n</document>", prompt, re.S)


class AnswerModel:
    """rag_graph.llm: query rewrite, answers and recall, from its inputs only."""

    def invoke(self, messages):
        system, last = messages[0]["content"], messages[-1]["content"]
        if system == rag_graph.QUERY_REWRITE_SYSTEM:
            return AIMessage(content=last.split("Original query: ", 1)[1].split("\n", 1)[0])
        if rag_graph.RECALL_SYSTEM in system:
            return AIMessage(content=self.recall(messages[1:-1], last))
        item = re.search(r"<referenced_item>\n(.*?)\n</referenced_item>", last, re.S)
        if item:
            # Cites the paper when it has documents, as the answer rule asks.
            cite = f" [Source: {PAPER_TITLE}]" if _document_bodies(last) else ""
            return AIMessage(content=f"In simpler words: {item[1]}{cite}")
        bodies = _document_bodies(last)
        if bodies:
            question = last.rsplit("Question: ", 1)[-1]
            return AIMessage(content=f"From the paper:\n{self.best_section(bodies, question)}\n"
                                     f"[Source: {PAPER_TITLE}]")
        return AIMessage(content="A general answer.")

    @staticmethod
    def best_section(bodies, question):
        """The paper section, among those it was given, that best matches the question."""
        sections = [part for body in bodies for part in re.split(r"\n(?=## )", body)]
        wanted = keywords(question)
        return max(sections, key=lambda part: len(wanted & keywords(part)))

    @staticmethod
    def recall(history, question):
        wanted = keywords(question) - {"discussed", "far"}
        text = " ".join(m.content for m in history)
        if not wanted:  # "what have we discussed so far?": a recap
            return "So far: " + first_line(text, 40)
        hits = [s for s in re.split(r"(?<=[.!?])\s+", text) if wanted & keywords(s)]
        return " ".join(hits) if hits else f"{rag_graph.RECALL_NOT_FOUND} I can search your papers for it."


class Summarizer:
    """summary_llm: keeps old sentences and adds a short tagged one per new turn."""

    def invoke(self, request):
        content = request[1]["content"]
        old = content.split("Existing summary:\n", 1)[1].split("\n\nNew turns:", 1)[0]
        new = re.findall(r"Turn (\d+)[^\n]*:\nUser: [^\n]*\nAssistant: (.*?)(?=\n\nTurn \d|\Z)", content, re.S)
        sentences = [] if old == "(none)" else [old]
        sentences += [self.sentence(n, answer) for n, answer in new]
        return AIMessage(content=" ".join(sentences))

    @staticmethod
    def sentence(n, answer):
        """A few words of the answer plus its bold key terms, as a model would."""
        text = re.sub(r"^#+ .*$|From the paper:|In simpler words:", " ", answer, flags=re.M)
        lead = first_line(re.sub(r"[*#]", "", text), 9).rstrip(".:")
        terms = re.findall(r"\*\*(.+?)\*\*", answer)[:3]
        return f"(T{n} · {PAPER_TITLE}) {lead}" + (f"; key terms {', '.join(terms)}." if terms else ".")


@pytest.fixture
def conversation(tmp_path, monkeypatch, chunks):
    monkeypatch.setattr(context, "HISTORY_MAX_TOKENS", 800)
    monkeypatch.setattr(context, "HISTORY_ANSWER_MAX_TOKENS", 400)
    monkeypatch.setattr(memory, "MEMORY_ENABLED", False)
    search = Search(chunks)
    monkeypatch.setattr(rag_graph, "vs_search", search)
    monkeypatch.setattr(rag_graph, "vs_list_papers", lambda session_id, user_id: [PAPER_TITLE])
    monkeypatch.setattr(rag_graph, "retrieval_llm_required", RequiredAgent())
    monkeypatch.setattr(rag_graph, "retrieval_llm", AutoAgent())
    monkeypatch.setattr(rag_graph, "llm", AnswerModel())
    monkeypatch.setattr(rag_graph, "relevancy_llm", type("R", (), {
        "invoke": staticmethod(lambda m: RelevancyDecision(is_relevant=True, reason="stub"))})())
    monkeypatch.setattr(rag_graph, "router_chain", type("C", (), {
        "invoke": staticmethod(lambda q: RouterDecision(route="retrieve"))})())
    monkeypatch.setattr(context, "summary_llm", Summarizer())
    graph = rag_graph.build_graph(db_path=str(tmp_path / "cp.db"))

    def invoke(message, thread):
        return graph.invoke({
            "messages": [HumanMessage(content=message)], "session_id": "smoke", "query": message,
            "route": None, "retrieved_docs": [], "retrieval_attempts": 0, "claim_verdict": None,
            "claim_source": None, "superseding_papers": [], "answer": None, "is_relevant": None,
            "rewrite_count": 0, "deep": False, "corpus": [], "user_id": None,
            "memory_context": "", "memory_debug": {}, "memory_hint": "",
            "guard_flagged": False, "guard_debug": {},
        }, {"configurable": {"thread_id": thread}})

    return invoke, search


def test_scripted_conversation(conversation):
    invoke, search = conversation
    records = run_conversation(invoke)
    failed = check(records)
    print("\n" + table(records, failed))
    assert not failed, "\n" + table(records, failed)
    # Turns 2 and 4 searched for the item itself.
    assert any(q.startswith("Lifting to 3D") for q in search.queries)
    assert any(q.startswith("Torchbearer agents") for q in search.queries)


def test_the_checks_catch_a_broken_run(conversation):
    """The checks are not vacuous: a run whose follow-ups and recall go wrong fails them."""
    invoke, _ = conversation
    records = run_conversation(invoke)
    for r in records:
        if r["turn"] == 2:
            r["answer"] = "Latency: two stages double the training budget."
        if r["turn"] == 13:
            r["answer"], r["route"] = "Quantum computing uses qubits.", "direct_answer"
        if r["turn"] == 7:
            r["retrieval_attempts"], r["answer"] = 0, "I wasn't able to find relevant information."
    failed = check(records)
    assert set(failed) == {2, 7, 13}


def test_the_checks_catch_an_uncited_follow_up(conversation):
    """Live smoke runs: turn 4 explained the right item from no cited source."""
    invoke, _ = conversation
    records = run_conversation(invoke)
    for r in records:
        if r["turn"] == 2:
            r["answer"] = re.sub(r"\s*\[Source:[^\]]*\]", "", r["answer"])
        if r["turn"] == 4:
            r["answer"] += " [Source: foonet_smoke_paper]\n\n" + UNCITED_NOTE
    assert check(records) == {2: ["no [Source: …] citation"], 4: ["uncited-source note"]}
