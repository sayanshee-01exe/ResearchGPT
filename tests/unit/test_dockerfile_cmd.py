"""The Dockerfile's CMD, run through a real `sh` with a stub uvicorn: the
shutdown bound expands from the environment, and uvicorn replaces the shell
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


def test_the_shutdown_bound_and_port_come_from_the_environment(tmp_path):
    _, seen = run(tmp_path, SHUTDOWN_GRACE_S="7", PORT="9123")
    argv = seen["argv"]
    assert argv[argv.index("--timeout-graceful-shutdown") + 1] == "7"
    assert argv[argv.index("--port") + 1] == "9123"


def test_the_defaults_apply_when_unset(tmp_path):
    _, seen = run(tmp_path)
    argv = seen["argv"]
    assert argv[argv.index("--timeout-graceful-shutdown") + 1] == "10"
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
