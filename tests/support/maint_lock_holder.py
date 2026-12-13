"""Hold the SQLite maintenance lock in its own OS process until a gate file
appears (tests/integration/test_maintenance_lock_processes.py).

    python tests/support/maint_lock_holder.py <db> api|shared|exclusive <ready file> <gate file>

api: open the store exactly as the API does (make_checkpointer, which takes
the shared lock first); shared/exclusive: the lock alone."""

import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from backend.checkpointer import make_checkpointer, take_maintenance_lock  # noqa: E402


def main() -> int:
    db, mode, ready, gate = sys.argv[1:5]
    if mode == "api":
        store = make_checkpointer(sqlite_path=db, url="")
    else:
        fd = take_maintenance_lock(db, exclusive=mode == "exclusive")
        if fd is None:
            Path(ready).write_text("refused")
            return 2
    Path(ready).write_text("held")
    deadline = time.monotonic() + 60
    while not os.path.exists(gate) and time.monotonic() < deadline:
        time.sleep(0.05)
    if mode == "api":
        store.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
