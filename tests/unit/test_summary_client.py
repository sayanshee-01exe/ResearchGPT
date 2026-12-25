"""The summary request, exactly as production builds and sends it, checked
for anything a gpt-5.x reasoning model rejects. No network: the HTTP layer is
an in-process mock transport."""

import json
import logging
from types import SimpleNamespace

import httpx
import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph.message import add_messages

from backend import context

# Reasoning models reject sampling and legacy-length parameters.
REJECTED = {
    "temperature", "top_p", "presence_penalty", "frequency_penalty", "logprobs",
    "top_logprobs", "logit_bias", "max_tokens", "functions", "function_call",
}
# What gpt-5.4-mini accepts ("none" verified live; "minimal" is gpt-5 only).
ACCEPTED_EFFORTS = {"none", "low", "medium", "high"}


def completion(content):
    return httpx.Response(200, json={
        "id": "c", "object": "chat.completion", "created": 0, "model": "gpt-5.4-mini",
        "choices": [{"index": 0, "finish_reason": "stop",
                     "message": {"role": "assistant", "content": content}}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    })


@pytest.fixture
def sent(monkeypatch):
    """Route the production client through a mock transport; collect requests."""
    mock = SimpleNamespace(requests=[], response=completion("The user asked about dense passage retrieval."))

    def handler(request):
        mock.requests.append((request.url.path, json.loads(request.content)))
        return mock.response

    client = context.make_summary_llm(http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    monkeypatch.setattr(context, "summary_llm", client)
    return mock


def turns():
    return context.split_turns(add_messages([], [
        HumanMessage("What is DPR?"), AIMessage("Dense passage retrieval. [Source: Paper A]")]))


def assert_acceptable(body):
    assert not REJECTED & body.keys(), REJECTED & body.keys()
    assert body["model"] == "gpt-5.4-mini"
    assert body.get("reasoning_effort") in ACCEPTED_EFFORTS
    assert body.get("n", 1) == 1 and "response_format" not in body and "tools" not in body
    assert body.keys() <= {"model", "messages", "stream", "reasoning_effort", "max_completion_tokens"}


def test_production_client_settings():
    llm = context.summary_llm
    assert llm.model_name == context.SUMMARY_MODEL == context.DEFAULT_SUMMARY_MODEL == "gpt-5.4-mini"
    assert llm.reasoning_effort == context.SUMMARY_REASONING_EFFORT == "none"
    assert llm.request_timeout == context.HISTORY_SUMMARY_TIMEOUT_S and llm.max_retries == 0


def test_payload_has_nothing_a_reasoning_model_rejects():
    llm = context.make_summary_llm()
    payload = llm._get_request_payload([{"role": "system", "content": "s"}, {"role": "user", "content": "u"}])
    assert not llm._use_responses_api(payload)  # Chat Completions, as the payload below assumes
    assert_acceptable({k: v for k, v in payload.items()})


def test_the_request_actually_sent(sent):
    assert context.summarize("", turns()) == "The user asked about dense passage retrieval."
    (path, body), = sent.requests
    assert path == "/v1/chat/completions"
    assert_acceptable(body)
    assert [m["role"] for m in body["messages"]] == ["system", "user"]
    assert all(isinstance(m["content"], str) for m in body["messages"])
    assert "[Source:" not in body["messages"][1]["content"]


def test_a_rejected_request_is_logged_with_its_status_and_code(sent, caplog, monkeypatch):
    """An API rejection shows its reason in the log, but never the API's own text."""
    sent.response = httpx.Response(400, json={"error": {
        "message": "Unsupported parameter: 'example'.", "type": "invalid_request_error",
        "param": "example", "code": "unsupported_parameter"}})
    monkeypatch.setattr(context, "HISTORY_ANSWER_MAX_TOKENS", 1)  # the older turn must go
    # The previous turn is always kept, so an older one is what gets summarised.
    messages = add_messages([], [m for turn in turns() for m in turn]
                            + [HumanMessage("And BM25?"), AIMessage("Sparse term matching."), HumanMessage("now")])
    state = {"messages": messages, "turn_start_id": messages[-1].id, "memory_debug": {}}
    with caplog.at_level(logging.WARNING, logger="backend.context"):
        _, _, debug = context.prepare_history(state, for_answer=True)
    assert (debug["summary_status"], debug["summary_error"]) == ("failed", "error")
    (record,) = [r for r in caplog.records if r.name == "backend.context"]
    assert "BadRequestError" in record.getMessage()
    assert "status 400, code unsupported_parameter" in record.getMessage()
    assert "Unsupported parameter: 'example'." not in record.getMessage()
