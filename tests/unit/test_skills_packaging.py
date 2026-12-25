"""The Docker image holds the skills where the app looks for them: the app is
run from a folder built from the Dockerfile's own COPY lines."""

import json
import os
import shutil
import subprocess
import sys
from fnmatch import fnmatch
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXPECTED = ["answer_research_question", "compare_papers", "explain_concept", "literature_review"]
PROBE = ("import json; from backend.memory import skills; "
         "print(json.dumps([skills.__file__, str(skills.SKILLS_DIR), sorted(s.name for s in skills.SKILLS)]))")


def build_layout(app: Path, skip: str = "") -> None:
    """Do the final stage's COPY lines, from the build context to WORKDIR."""
    for line in (ROOT / "Dockerfile").read_text().split("FROM ")[-1].splitlines():
        if not line.startswith("COPY ") or "--from=" in line or (skip and skip in line):
            continue
        source, target = line.split()[1:]
        if (ROOT / source).is_dir():
            shutil.copytree(ROOT / source, app / target, ignore=shutil.ignore_patterns("__pycache__"))
        else:
            shutil.copy(ROOT / source, app / target)


def run_app(app: Path, **env) -> tuple[list, str]:
    environment = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    done = subprocess.run([sys.executable, "-c", PROBE], cwd=app, env={**environment, **env},
                          capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout), done.stderr


def test_the_image_layout_gives_the_running_app_every_skill(tmp_path):
    app = tmp_path.resolve() / "app"
    app.mkdir()
    build_layout(app)
    (module, folder, names), stderr = run_app(app)
    assert module.startswith(str(app)) and folder == str(app / "skills")  # the copy ran, not this checkout
    assert names == EXPECTED == sorted(p.stem for p in (ROOT / "skills").glob("*.md"))
    assert "skill" not in stderr


def test_dockerignore_does_not_drop_the_skills():
    patterns = [p for p in (ROOT / ".dockerignore").read_text().split() if not p.startswith("#")]
    for path in ["skills", *(f"skills/{name}.md" for name in EXPECTED)]:
        assert not any(fnmatch(path, p.rstrip("/")) for p in patterns), path


def test_a_missing_skills_folder_is_reported_unless_memory_is_switched_off(tmp_path):
    app = tmp_path / "app"
    app.mkdir()
    build_layout(app, skip="skills/")
    (_, _, names), stderr = run_app(app)
    assert names == []
    assert all(name in stderr for name in EXPECTED) and str(tmp_path) not in stderr
    _, stderr = run_app(app, MEMORY_ENABLED="false")  # skills are off on purpose
    assert "skill" not in stderr
