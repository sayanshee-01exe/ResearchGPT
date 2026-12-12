"""Opt-in: the scripted conversation against the real model, Qdrant and graph.

Deselected by default (pyproject addopts). Run with
    pytest -m live tests/live/test_conversation_smoke.py -s
Uses OPENAI_API_KEY, QDRANT_URL and QDRANT_API_KEY from .env, about 55
gpt-5.4-mini calls, and one throwaway Qdrant collection (papeer_smoke_<uuid>)
that is deleted at the end. Memory is off and checkpoints go to a temp DB.
The same script and checks run hermetically in
tests/unit/test_conversation_script.py.
"""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest
from dotenv import dotenv_values

from tests.conversation_script import check, table

REPO = Path(__file__).resolve().parents[2]

# Set by tests/conftest.py for hermetic tests; the child must not inherit them.
DUMMIES = {"OPENAI_API_KEY", "QDRANT_URL", "QDRANT_API_KEY", "TAVILY_API_KEY", "JWT_SECRET", "PAPEER_MEMORY_DB"}
PINNED = ("MEMORY_", "GUARD_", "UPLOAD_", "RATE_", "HISTORY_")


@pytest.mark.live
def test_scripted_conversation_live():
    env_file = dotenv_values(REPO / ".env")
    if not env_file.get("OPENAI_API_KEY") or not env_file.get("QDRANT_URL"):
        pytest.skip("no OPENAI_API_KEY / QDRANT_URL in .env")
    work = tempfile.mkdtemp(prefix="papeer-smoke-run-")
    env = {k: v for k, v in os.environ.items() if k not in DUMMIES and not k.startswith(PINNED)}
    env.update({
        "PYTHONPATH": str(REPO),
        "HISTORY_MAX_TOKENS": "800",
        "HISTORY_ANSWER_MAX_TOKENS": "400",
        "MEMORY_ENABLED": "false",
        "PAPEER_MEMORY_DB": str(Path(work) / "memory.db"),
    })
    result = subprocess.run(
        [sys.executable, str(REPO / "tests" / "live" / "conversation_runner.py")],
        cwd=work, env=env, capture_output=True, text=True, timeout=1200,
    )
    line = next((x for x in result.stdout.splitlines() if x.startswith("RESULT_JSON ")), None)
    assert line, f"runner failed (exit {result.returncode}):\n{result.stderr[-4000:]}"
    out = json.loads(line.removeprefix("RESULT_JSON "))
    assert out["collection"].startswith("papeer_smoke_") and out["deleted"], out["collection"]

    records = out["records"]
    failed = check(records)
    # Every turn's answer, for diagnosis: a failure often lies in the turn before.
    saved = Path(work) / "conversation.json"
    saved.write_text(json.dumps(out, indent=2))
    report = table(records, failed) + f"\nmodel calls: {out['calls']}\nall answers: {saved}"
    print("\n" + report)
    for r in records:
        if r["turn"] in failed or r["turn"] + 1 in failed:
            print(f"\n--- turn {r['turn']}: {r['message']}\n{r['answer'][:800]}")
    assert not failed, "\n" + report
