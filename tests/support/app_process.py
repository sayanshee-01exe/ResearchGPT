"""Run the real app (backend.api under uvicorn) as its own process, for the
multi-process Postgres tests: python tests/support/app_process.py PORT.

It inherits the test suite's pinned environment (dummy keys, DATABASE_URL
pointing at the local test schema, PAPEER_* files in a temp dir), and keeps
the suite's restrictions: sockets may only reach loopback, and the graph,
the naming model and memory are fakes, so nothing leaves the machine.

The fake graph blocks after its first event until the file named by
APP_GATE_FILE exists, after writing APP_ENTERED_FILE: the test controls it.
"""

import os
import socket
import sys
import time
from pathlib import Path

LOOPBACK = {"127.0.0.1", "::1", "localhost"}
_connect, _connect_ex = socket.socket.connect, socket.socket.connect_ex


def _allowed(address) -> bool:
    return not isinstance(address, tuple) or address[0] in LOOPBACK


def _guarded_connect(self, address):
    if not _allowed(address):
        raise OSError(f"test app process: network access to {address[0]} is disabled")
    return _connect(self, address)


def _guarded_connect_ex(self, address):
    if not _allowed(address):
        raise OSError(f"test app process: network access to {address[0]} is disabled")
    return _connect_ex(self, address)


socket.socket.connect = _guarded_connect
socket.socket.connect_ex = _guarded_connect_ex

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import uvicorn  # noqa: E402

from backend import api  # noqa: E402  (configures the Postgres lock and checkpointer)

GATE = Path(os.environ["APP_GATE_FILE"])
ENTERED = Path(os.environ["APP_ENTERED_FILE"])


class FileGateGraph:
    def stream(self, input_state, config, stream_mode=None):
        yield ("debug", {"type": "task", "payload": {"name": "router"}})
        ENTERED.write_text(str(os.getpid()))
        deadline = time.monotonic() + 60
        while not GATE.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        yield ("debug", {"type": "task", "payload": {"name": "generate_answer"}})

    def get_state(self, config):
        class State:
            values = {"answer": "An answer.", "messages": []}

        return State()


api.graph = FileGateGraph()
api.recover_thread = lambda graph, config: False
api.generate_session_name = lambda message: "Process Test"
api.log_turn = lambda *a, **k: None
api.maybe_consolidate = lambda user_id: None

if __name__ == "__main__":
    uvicorn.run(api.app, host="127.0.0.1", port=int(sys.argv[1]), log_level="warning")
