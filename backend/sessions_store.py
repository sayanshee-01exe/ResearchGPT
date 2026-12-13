"""Chat records (sessions.json), shared by the API and backend/maintenance.py.

Two processes write this file: the API, and the maintenance command when it
expires chats. So every read-modify-write goes through update(), which holds
a cross-process lock (fcntl.flock on "<file>.lock") as well as an in-process
one, and every save is atomic (temp file, then os.replace), so a plain load()
never sees half a file. The lock is held for these short updates only, never
while papers or a checkpoint are being deleted.

A chat is deleted in three steps (delete_chat): mark the record, delete its
data with the lock released, then remove the record. A marked record counts
as gone everywhere (the API answers 404 and never writes to its thread), and
one left marked by a crash is finished by the next maintenance run.
"""

import fcntl
import json
import logging
import os
import tempfile
import threading
from collections.abc import Callable
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from backend.checkpointer import LockLost
from backend.guardrails.output import describe_error

logger = logging.getLogger(__name__)

LEGACY_OWNER = "legacy"
EXPIRING = "expiring"  # maintenance expiry; memory is kept
DELETING = "deleting"  # the user's delete; memory is forgotten too
MARKS = (EXPIRING, DELETING)

_mutex = threading.Lock()


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def load(path: Path) -> dict:
    try:
        sessions = json.loads(Path(path).read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return {}
    # Sessions created before auth existed have no owner. Tag them so they are
    # never matched by a real user id rather than leaving the field absent.
    for session in sessions.values():
        session.setdefault("user_id", LEGACY_OWNER)
    return sessions


def _save(path: Path, sessions: dict) -> None:
    path = Path(path)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent or ".")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(sessions, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


@contextmanager
def _locked(path: Path):
    path = Path(path)
    with _mutex, open(path.with_name(path.name + ".lock"), "a") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock_file, fcntl.LOCK_UN)


def update(path: Path, fn: Callable[[dict], Any]) -> Any:
    """Load, let fn change the sessions in place, save; under both locks.
    Returns fn's result. Raising in fn saves nothing."""
    with _locked(path):
        sessions = load(path)
        result = fn(sessions)
        _save(path, sessions)
        return result


def is_marked(record: dict | None) -> bool:
    return bool(record) and record.get("status") in MARKS


def touch(path: Path, session_id: str, when: str | None = None) -> bool:
    """Set last_active. False when the chat is gone or being deleted."""
    def set_active(sessions: dict) -> bool:
        record = sessions.get(session_id)
        if record is None or is_marked(record):
            return False
        record["last_active"] = when or now_iso()
        return True

    return update(path, set_active)


def _parse(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        moment = datetime.fromisoformat(value)
    except ValueError:
        return None
    # created_at used to be written in the server's local time, without a zone.
    return moment.astimezone(timezone.utc)


def last_activity(record: dict) -> datetime | None:
    """last_active, else created_at, else None (never expires)."""
    return _parse(record.get("last_active")) or _parse(record.get("created_at"))


_ANY = object()


def delete_chat(
    session_id: str,
    *,
    path: Path,
    mark: str,
    delete_vectors: Callable[[str], bool],
    delete_checkpoint: Callable[[str], None],
    forget_memory: Callable[[], None] | None = None,
    expect_last_active: Any = _ANY,
    resume: bool = False,
    still_held: Callable[[], bool] | None = None,
) -> dict:
    """Delete a chat in three steps; the sessions lock is never held while
    data is deleted.

    1. Locked: mark the record. Skipped ("gone") if it is missing or already
       marked, or ("changed") if its last_active is not expect_last_active.
       resume=True finishes a record a crash (or a failed cleanup) left with
       this same mark.
    2. Unlocked: the papers (Qdrant), the checkpoint, then memory if
       forget_memory is given. Each part is attempted; a part that fails
       leaves the mark in place, the outcome is "failed" (with the failed
       parts), and the record stays, hidden (a marked chat is gone to every
       request), for a retry. Every part is idempotent, so a retry with
       resume=True finishes the delete.
    3. Locked, only when every part succeeded: remove the record.

    still_held: whether the caller still owns the chat's thread lock, checked
    before every data step; once it is lost, LockLost is raised and the
    record stays marked, so the next maintenance run finishes the delete.
    """
    def check_held() -> None:
        if still_held is not None and not still_held():
            raise LockLost(f"lost the lock on chat {session_id} while deleting it")

    def mark_record(sessions: dict) -> str | None:
        record = sessions.get(session_id)
        if record is None:
            return "gone"
        if resume:
            return None if record.get("status") == mark else "gone"
        if is_marked(record):
            return "gone"
        if expect_last_active is not _ANY and record.get("last_active") != expect_last_active:
            return "changed"
        record["status"] = mark
        return None

    check_held()
    skipped = update(path, mark_record)
    if skipped:
        return {"outcome": skipped}

    failed: list[str] = []

    def attempt(part: str, step: Callable[[], Any]) -> Any:
        check_held()
        try:
            return step()
        except LockLost:
            raise
        except Exception as e:
            logger.error("deleting the %s of session %s failed: %s", part, session_id, describe_error(e))
            failed.append(part)
            return None

    vectors_deleted = attempt("papers", lambda: delete_vectors(session_id))
    attempt("checkpoint", lambda: delete_checkpoint(session_id))
    if forget_memory is not None:
        attempt("memory", forget_memory)

    if failed:
        logger.error("delete of session %s left marked (%s): failed parts %s", session_id, mark, ", ".join(failed))
        return {
            "outcome": "failed",
            "failed": failed,
            "vectors_deleted": "papers" not in failed and bool(vectors_deleted),
            "checkpoints_deleted": "checkpoint" not in failed,
            "memory_deleted": forget_memory is not None and "memory" not in failed,
        }

    def remove(sessions: dict) -> None:
        record = sessions.get(session_id)
        if record is not None and record.get("status") == mark:
            del sessions[session_id]

    check_held()
    update(path, remove)
    return {
        "outcome": "deleted",
        "vectors_deleted": bool(vectors_deleted),
        "checkpoints_deleted": True,
        "memory_deleted": forget_memory is not None,
    }
