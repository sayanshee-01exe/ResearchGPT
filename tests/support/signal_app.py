"""The real app under a real uvicorn, whose chat and /btw answers wait for
ever inside a wait that a cancel can end: python tests/support/signal_app.py
PORT. Everything else is as in app_process.py (fakes, loopback only)."""

import sys
import threading
from types import SimpleNamespace

from app_process import FileGateGraph, api, uvicorn

from backend import deadlines, lifecycle


class WaitingGraph(FileGateGraph):
    def stream(self, input_state, config, stream_mode=None):
        yield ("debug", {"type": "task", "payload": {"name": "router"}})
        deadlines.pause(60)


def waiting(query):
    yield "Waiting for more. "
    deadlines.pause(60)


real_drain = lifecycle.running.drain


def drain():
    # From the event loop, never from inside the signal handler.
    frame, names = sys._getframe(), []
    while frame := frame.f_back:
        names.append(frame.f_code.co_name)
    print("DRAIN", threading.current_thread() is threading.main_thread(), "_handle" in names, flush=True)
    real_drain()


api.graph = WaitingGraph()
api.handle_btw = waiting
api.StreamRedactor = lambda: SimpleNamespace(feed=lambda text: text, finish=lambda: "", abort=lambda: None)
lifecycle.running.drain = drain

if __name__ == "__main__":
    uvicorn.run(api.app, host="127.0.0.1", port=int(sys.argv[1]), log_level="info",
                timeout_graceful_shutdown=int(sys.argv[2]))
