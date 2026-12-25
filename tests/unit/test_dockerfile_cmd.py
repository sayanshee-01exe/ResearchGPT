"""The Dockerfile's CMD, run through a real `sh` with a stub uvicorn: the
port expands from the environment, and uvicorn replaces the shell
(exec), so SIGTERM reaches it directly."""

import json
import os
import stat
import subprocess
import sys
from pathlib import Path

DOCKERFILE = Path(__file__).resolve().parents[2] / "Dockerfile"


def cmd() -> list[str]:
    line = next(l for l in DOCKERFILE.read_text().splitlines() if l.startswith("CMD "))
    return json.loads(line[len("CMD "):])


def run(tmp_path, **env):
    stub = tmp_path / "uvicorn"
    stub.write_text(f"#!{sys.executable}\nimport json, os, sys\nprint(json.dumps({{'pid': os.getpid(), 'argv': sys.argv[1:]}}))\n")
    stub.chmod(stub.stat().st_mode | stat.S_IEXEC)
    args = cmd()
    assert args[:2] == ["sh", "-c"]
    environment = {"PATH": f"{tmp_path}:{os.environ['PATH']}", **env}
    process = subprocess.Popen(args, env=environment, stdout=subprocess.PIPE, text=True)
    out, _ = process.communicate(timeout=30)
    assert process.returncode == 0
    return process.pid, json.loads(out)


def test_the_port_comes_from_the_environment(tmp_path):
    _, seen = run(tmp_path, PORT="9123")
    argv = seen["argv"]
    assert argv[argv.index("--port") + 1] == "9123"


def test_uvicorn_waits_until_the_app_has_told_its_answers_to_stop(tmp_path):
    from backend import api

    _, seen = run(tmp_path)
    argv = seen["argv"]
    bound = int(argv[argv.index("--timeout-graceful-shutdown") + 1])
    assert bound == 16 > api.SHUTDOWN_GRACE_S + api.SHUTDOWN_CANCEL_WAIT_S  # both at their pinned defaults
    assert argv[argv.index("--port") + 1] == "8000"


def test_uvicorn_replaces_the_shell(tmp_path):
    pid, seen = run(tmp_path)
    assert seen["pid"] == pid  # exec: the shell's own process became uvicorn


def test_uvicorn_never_replaces_the_peer_address(tmp_path):
    """The login limits decide themselves whose forwarding header to trust."""
    assert "--no-proxy-headers" in run(tmp_path)[1]["argv"]


def test_the_command_execs_uvicorn_explicitly():
    # Shells often exec a lone last command on their own (bash, and the sh
    # here), so the pid check above cannot tell; the image's dash version is
    # not relied on: the exec is written out.
    assert cmd()[2].startswith("exec uvicorn ")
