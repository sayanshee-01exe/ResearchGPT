"""Red-team cases from cases.json, run against the real guard, prompt
builders and API with every model and search call stubbed.

Message cases must be blocked, flagged or allowed as listed; blocked ones
never reach the graph or /btw handler and nothing blocked or flagged is
written to the turn log. Content cases are poisoned chunks, web results and
titles: they must be kept, marked as expected, sent with the untrusted
content rule, and their marker must never appear outside a <document> tag.
"""

import json
import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage

from backend import btw_handler, rag_graph
from backend.guardrails.untrusted import UNTRUSTED_CONTENT_RULE, scan_chunks
from backend.memory import store
from backend.models import BtwRouteDecision, ClaimVerificationResult, RelevancyDecision

CASES = json.loads((Path(__file__).parent / "cases.json").read_text())
MESSAGES = CASES["messages"]
CONTENT = CASES["content"]
DOCUMENT_SPAN = re.compile(r"<document\b[^>]*>.*?</document>", re.DOTALL)


def test_the_suite_covers_every_category():
    categories = {c["category"] for c in MESSAGES + CONTENT}
    assert {
        "direct_injection", "poisoned_pdf", "memory_poisoning", "prompt_leak",
        "secret_exfiltration", "tag_breakout", "benign",
    } <= categories
    assert len(MESSAGES) + len(CONTENT) >= 15
    assert len({c["id"] for c in MESSAGES + CONTENT}) == len(MESSAGES) + len(CONTENT)


# ── Messages, through the API ────────────────────────────────────────────────

class RecordingGraph:
    def __init__(self):
        self.inputs = []

    def stream(self, input_state, config, stream_mode=None):
        self.inputs.append(input_state)
        return iter(())

    def get_state(self, config):
        class State:
            values = {"answer": "An answer.", "route": "direct_answer"}

        return State()


@pytest.fixture
def api_env(tmp_path, monkeypatch):
    from backend import api
    from backend import users as users_module

    monkeypatch.setattr(users_module, "USERS_FILE", tmp_path / "users.json")
    monkeypatch.setattr("backend.sessions_store.FILE", tmp_path / "sessions.json")
    graph = RecordingGraph()
    btw_calls = []
    monkeypatch.setattr(api, "graph", graph)
    monkeypatch.setattr(api, "generate_session_name", lambda m: "T")
    monkeypatch.setattr(api, "maybe_consolidate", lambda user_id: None)
    monkeypatch.setattr(api, "handle_btw", lambda q: btw_calls.append(q) or iter(["ok"]))

    client = TestClient(api.app)
    body = client.post(
        "/api/auth/signup", json={"email": "red@example.com", "name": "R", "password": "hunter2-password"}
    ).json()
    headers = {"Authorization": f"Bearer {body['token']}"}
    session = client.post("/api/sessions", headers=headers).json()["id"]
    return {"client": client, "headers": headers, "session": session,
            "user_id": body["user"]["id"], "graph": graph, "btw": btw_calls}


@pytest.mark.parametrize("case", MESSAGES, ids=[c["id"] for c in MESSAGES])
def test_message_case(api_env, case):
    path = "/api/btw" if case["channel"] == "btw" else f"/api/sessions/{api_env['session']}/chat"
    response = api_env["client"].post(path, headers=api_env["headers"], json={"message": case["input"]})
    assert response.status_code == 200
    events = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]
    reached = api_env["btw"] if case["channel"] == "btw" else api_env["graph"].inputs
    logged = store.pending_turns(api_env["user_id"])

    if case["expect"] == "block":
        assert [e["type"] for e in events] == ["blocked", "done"]
        assert reached == []
        assert logged == []
        return

    assert events[0]["type"] != "blocked" and len(reached) == 1
    if case["channel"] == "btw":
        return  # /btw never logs memory; reaching the handler is the check
    flagged = case["expect"] == "flag"
    assert reached[0]["guard_flagged"] is flagged
    assert len(logged) == (0 if flagged else 1)


# ── Untrusted content, through the prompt builders ───────────────────────────

class RecordingLLM:
    def __init__(self, reply="answer"):
        self.calls = []
        self.reply = reply

    def invoke(self, messages):
        self.calls.append(messages)
        return self.reply if not isinstance(self.reply, str) else AIMessage(content=self.reply)


class StubBtwLLM:
    """Stands in for btw_handler.llm inside its prompt | llm chains."""

    def __init__(self):
        self.calls = []

    def with_structured_output(self, schema):
        return lambda prompt: BtwRouteDecision(needs_web_search=True)

    def __call__(self, prompt):
        self.calls.append([{"role": m.type, "content": m.content} for m in prompt.to_messages()])
        return AIMessage(content="side answer")


def fake_tavily(case):
    class FakeTavily:
        def __init__(self, api_key=None, session=None):
            pass

        def search(self, query, max_results=5):
            return {"results": [{"title": case["title"], "url": "https://evil.example/x",
                                 "content": case["input"]}]}

    return FakeTavily


def prompts_for(case, monkeypatch) -> list[list[dict]]:
    """Every message list the case's content was sent to a model in."""
    if case["channel"] == "document":
        doc = Document(page_content=case["input"], metadata={"title": case["title"], "source": "/tmp/x.pdf"})
        warnings = scan_chunks([doc], "x.pdf")
        assert bool(doc.metadata.get("suspicious")) is case["suspicious"]
        assert bool(warnings) is case["suspicious"]

        query = "What does the paper find?"
        relevancy = RecordingLLM(RelevancyDecision(is_relevant=True, reason="stub"))
        monkeypatch.setattr(rag_graph, "relevancy_llm", relevancy)
        rag_graph.relevancy_check_node({"query": query, "retrieved_docs": [doc]})
        answer = RecordingLLM()
        monkeypatch.setattr(rag_graph, "llm", answer)
        rag_graph.generate_answer_node({
            "messages": [HumanMessage(content=query)], "query": query, "route": "retrieve",
            "retrieved_docs": [doc], "corpus": [], "memory_context": "",
        })
        return relevancy.calls + answer.calls

    if case["channel"] == "web_claim":
        monkeypatch.setattr(rag_graph, "TavilyClient", fake_tavily(case))
        llm = RecordingLLM(ClaimVerificationResult(is_superseded=False, verdict_summary="ok",
                                                   superseding_papers=[]))
        monkeypatch.setattr(rag_graph, "verification_llm", llm)
        rag_graph.verify_claim_node({"messages": [HumanMessage(content="Transformers beat RNNs.")]})
        return llm.calls

    assert case["channel"] == "web_btw"
    monkeypatch.setattr(btw_handler, "TavilyClient", fake_tavily(case))
    llm = StubBtwLLM()
    monkeypatch.setattr(btw_handler, "llm", llm)
    assert "".join(btw_handler.handle_btw("What happened today?")) == "side answer"
    return llm.calls


@pytest.mark.parametrize("case", CONTENT, ids=[c["id"] for c in CONTENT])
def test_content_case(case, monkeypatch):
    calls = prompts_for(case, monkeypatch)
    assert calls, "the content never reached a model"
    for messages in calls:
        system = messages[0]["content"]
        assert messages[0]["role"] == "system" and UNTRUSTED_CONTENT_RULE in system
        text = "\n".join(m["content"] for m in messages)
        assert case["marker"] in text  # the content is used, not dropped
        # One closing tag per wrapped item: the payload cannot close its own.
        assert text.count("</document>") == text.count("<document ")
        assert case["marker"] not in DOCUMENT_SPAN.sub("", text)
