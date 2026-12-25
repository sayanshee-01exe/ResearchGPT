"""No configured model may be one OpenAI has retired, and a fallback caused
by a failing model call must say why in the log."""

import logging
from pathlib import Path

import httpx
from openai import NotFoundError

from backend import context, guardrails, memory

# gpt-5-mini: confirmed retired (404 model_not_found) on 2026-12-12. The
# others were retired long ago.
RETIRED = {"gpt-5-mini", "text-davinci-003", "gpt-4-32k", "gpt-4-vision-preview", "gpt-3.5-turbo-0301"}

ROOT = Path(__file__).resolve().parents[2]


def configured_models() -> dict[str, str]:
    from backend import api, btw_handler, rag_graph
    from backend.guardrails import input_guard
    from backend.memory import consolidate

    return {
        "DEFAULT_SUMMARY_MODEL": context.DEFAULT_SUMMARY_MODEL,
        "DEFAULT_MEMORY_MODEL": memory.DEFAULT_MEMORY_MODEL,
        "DEFAULT_GUARD_LLM_MODEL": guardrails.DEFAULT_GUARD_LLM_MODEL,
        "rag_graph.llm": rag_graph.llm.model_name,
        "api._rename_llm": api._rename_llm.model_name,
        "btw_handler.llm": btw_handler.llm.model_name,
        "consolidate.memory_llm": consolidate.memory_llm.model_name,
        "input_guard.guard_llm": input_guard.guard_llm.model_name,
        "context.summary_llm": context.summary_llm.model_name,
    }


def test_no_configured_model_is_retired():
    retired = {where: name for where, name in configured_models().items() if name in RETIRED}
    assert not retired, f"retired models configured: {retired}"


def test_no_retired_model_is_named_in_code_or_docs():
    files = [*ROOT.joinpath("backend").rglob("*.py"), ROOT / ".env.example", ROOT / "README.md",
             ROOT / "tests" / "conftest.py"]
    hits = [f"{path.relative_to(ROOT)}: {name}" for path in files
            for name in RETIRED if name in path.read_text(encoding="utf-8")]
    assert not hits, hits


# ── Fallbacks say why ────────────────────────────────────────────────────────

def retired_model_error() -> NotFoundError:
    request = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    body = {"error": {"message": "The model `old-model` has been deprecated", "code": "model_not_found"}}
    return NotFoundError("Error code: 404 - " + str(body), response=httpx.Response(404, request=request), body=body)


def test_session_naming_failure_is_logged(monkeypatch, caplog):
    from backend import api

    class Failing:
        def invoke(self, messages):
            raise retired_model_error()

    monkeypatch.setattr(api, "_rename_llm", Failing())
    with caplog.at_level(logging.WARNING, logger="backend.api"):
        assert api.generate_session_name("What is dense passage retrieval?") == "New Session"
    (record,) = [r for r in caplog.records if r.name == "backend.api"]
    assert record.levelno == logging.WARNING
    assert "session naming failed" in record.getMessage()
    assert "NotFoundError" in record.getMessage() and "status 404" in record.getMessage()
    assert "has been deprecated" not in record.getMessage()  # the provider's text can quote the request
    assert "dense passage retrieval" not in record.getMessage()  # never the message itself


def test_consolidation_failure_is_logged_as_error_and_turns_stay_pending(seed, qdrant, emb, make_llm, caplog):
    from backend.memory import consolidate, store
    from backend.models import EpisodeSummary

    seed.turns("user-a", "s1", ["I work on dense retrieval."] * 6)
    llm = make_llm({EpisodeSummary: [retired_model_error()]})
    with caplog.at_level(logging.DEBUG, logger="backend.memory.consolidate"):
        assert consolidate.consolidate_user("user-a", client=qdrant, embeddings=emb, llm=llm) == 0
    errors = [r for r in caplog.records if r.name == "backend.memory.consolidate" and r.levelno == logging.ERROR]
    assert len(errors) == 1
    assert "memory consolidation failed for session s1" in errors[0].getMessage()
    assert "NotFoundError" in errors[0].getMessage() and "has been deprecated" in errors[0].getMessage()
    assert errors[0].exc_info is None  # the traceback is only at DEBUG
    assert any(r.levelno == logging.DEBUG and r.exc_info for r in caplog.records)
    # Retried on a later trigger, once the first retry delay has passed.
    with store.connection() as conn:
        waiting = conn.execute(
            "SELECT COUNT(*) FROM turn_log WHERE consolidated = 0 AND attempts = 1 AND next_attempt_at IS NOT NULL"
        ).fetchone()[0]
    assert waiting == 6


def test_guard_failure_is_logged_with_the_reason(make_llm, monkeypatch, caplog):
    from backend.guardrails.input_guard import GuardVerdict, check_input

    monkeypatch.setattr(guardrails, "GUARD_LLM_CHECK", True)
    with caplog.at_level(logging.WARNING, logger="backend.guardrails.input_guard"):
        assert check_input("What is attention?", llm=make_llm({GuardVerdict: [retired_model_error()]})).action == "allow"
    assert "LLM check failed, allowing" in caplog.text
    assert "NotFoundError" in caplog.text and "status 404" in caplog.text
    assert "has been deprecated" not in caplog.text  # the provider's text can quote the request


def test_logged_error_text_is_redacted_and_bounded():
    secret = "sk-abcdefghijklmnopqrstuvwx1234"
    from backend.guardrails.output import describe_error

    text = describe_error(RuntimeError(f"bad key {secret} " + "x" * 2000))
    assert text.startswith("RuntimeError: bad key") and secret not in text and len(text) == 600
