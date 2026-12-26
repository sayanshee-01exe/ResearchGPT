"""evaluate.py loads and finds its report by the app's own visibility rules,
in records and collections of its own. No evaluation is run."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_the_evaluation_finds_its_report_and_touches_nothing_else(tmp_path):
    real, results = tmp_path / "sessions.json", ROOT / "eval_results.json"
    real.write_text('{"mine": {"id": "mine", "user_id": "u1"}}')
    before = real.read_bytes(), hashlib.sha256(results.read_bytes()).digest(), sorted(os.listdir(ROOT))
    run = subprocess.run([sys.executable, str(ROOT / "tests/support/evaluation_app.py")], cwd=tmp_path, text=True,
                         capture_output=True, timeout=120, env={
                             **os.environ, "PAPEER_SESSIONS_FILE": str(real), "MEMORY_ENABLED": "true"})
    assert run.returncode == 0, run.stderr[-2000:]
    out = json.loads(next(line for line in run.stdout.splitlines() if line.startswith("RESULT "))[7:])
    assert out["sessions_file"] == str(Path(out["eval_dir"]) / "sessions.json")
    assert out["records"] and out["prefix"] and out["states"] == ["ready"] and out["memory"] is False
    assert "Report section 5" in out["context"] and out["stranger"] == []
    assert out["left"] == out["expected_left"] and out["dir_gone"]  # one failed, and its name is printed
    assert "Could not delete the Qdrant collection of evaluation_session_" in run.stdout
    assert "secret" not in run.stdout + run.stderr
    assert before == (real.read_bytes(), hashlib.sha256(results.read_bytes()).digest(), sorted(os.listdir(ROOT)))
    assert os.listdir(tmp_path) == ["sessions.json"]
