"""Chat records (sessions.json), shared by the API and backend/maintenance.py.

Two processes write this file: the API, and the maintenance command when it
expires chats. So every read-modify-write goes through update(), under
backend/json_store.py's cross-process lock, and a damaged file is refused,
never read as "no chats". The lock is held for these short updates only,
never while papers or a checkpoint are being deleted.

A chat is deleted in three steps (delete_chat): mark the record, delete its
data with the lock released, then remove the record. A marked record counts
as gone everywhere (the API answers 404 and never writes to its thread), and
one left marked by a crash is finished by the next maintenance run.

A record's "documents" is the registry of what was loaded into the chat, and
"loader" the lock token of the last one to load (backend/documents.py).
Neither is ever sent to a client: see public().
"""

import logging
import os
import re
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from backend import json_store
from backend.checkpointer import LockLost
from backend.guardrails.output import describe_error

load_dotenv()
logger = logging.getLogger(__name__)

FILE = Path(os.environ.get("PAPEER_SESSIONS_FILE", "sessions.json"))

LEGACY_OWNER = "legacy"
EXPIRING = "expiring"  # maintenance expiry; memory is kept
DELETING = "deleting"  # the user's delete; memory is forgotten too
MARKS = (EXPIRING, DELETING)

INDEXING, READY, DISCARDED = "indexing", "ready", "discarded"  # a document's states
_INGESTION_ID = re.compile(r"[0-9a-f]{32}")


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _valid(session_id: str, record: dict) -> bool:
    # Only what is there is checked: chats from before auth have no user_id,
    # and one without dates simply never expires.
    return (record.get("id", session_id) == session_id
            and isinstance(record.get("is_named", False), bool)
            and json_store.strings(record, optional=("user_id", "name", "created_at", "last_active", "status", "loader"))
            and _valid_documents(record.get("documents", {})))


def _valid_documents(documents: Any) -> bool:
    """Records from before the registry have none."""
    return isinstance(documents, dict) and all(
        _INGESTION_ID.fullmatch(ingestion) and isinstance(entry, dict)
        and json_store.strings(entry, required=("identity", "title", "fingerprint", "at"))
        and entry.get("state") in (INDEXING, READY, DISCARDED)
        and type(entry.get("chunks")) is int and entry["chunks"] > 0 and _parse(entry["at"]) is not None
        for ingestion, entry in documents.items())


def discard_unfinished(documents: dict) -> None:
    for entry in documents.values():
        if entry["state"] == INDEXING:
            entry.update(state=DISCARDED, at=now_iso())


def end_loads(record: dict, loader: str = "") -> None:
    """For the new holder of the chat's lock: a load that is not finished now
    never will be, since a load holds that lock from before it starts."""
    discard_unfinished(record.get("documents", {}))
    record["loader"] = loader


def public(record: dict) -> dict:
    return {key: value for key, value in record.items() if key not in ("documents", "loader")}


def _tag_legacy(sessions: dict) -> dict:
    # Sessions created before auth existed have no owner. Tag them so they are
    # never matched by a real user id rather than leaving the field absent.
    for session in sessions.values():
        session.setdefault("user_id", LEGACY_OWNER)
    return sessions


def load(path: Path) -> dict:
    return _tag_legacy(json_store.load(path, _valid))


def update(path: Path, fn: Callable[[dict], Any]) -> Any:
    """Load, let fn change the sessions in place, save; under the file's
    lock. Returns fn's result. Raising in fn saves nothing."""
    return json_store.update(path, lambda sessions: fn(_tag_legacy(sessions)), _valid)


def is_marked(record: dict | None) -> bool:
    return bool(record) and record.get("status") in MARKS


def touch(path: Path, session_id: str, when: str | None = None, *, new_owner: bool = False) -> bool:
    """Set last_active. False when the chat is gone or being deleted.
    new_owner: the caller has just got the chat's lock."""
    def set_active(sessions: dict) -> bool:
        record = sessions.get(session_id)
        if record is None or is_marked(record):
            return False
        record["last_active"] = when or now_iso()
        if new_owner and "loader" in record:
            end_loads(record)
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
