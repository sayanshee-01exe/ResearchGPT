"""Housekeeping for the chat store: python -m backend.maintenance.

  --prune-checkpoints  keep only each thread's latest checkpoint (and its
                       pending writes); SqliteSaver keeps one per graph step.
  --expire-chats       delete chats idle for CHAT_TTL_DAYS (0, the default,
                       expires nothing), and finish deletes a crash left
                       half done.
  --apply              without it, nothing changes: a dry run that reports
                       what would be pruned or deleted.
  --vacuum             with --apply: shrink checkpoints.db afterwards.
  --retry-abandoned-memory
                       make the long-term-memory turns that consolidation
                       gave up on (PAPEER_MEMORY_DB, every user) pending
                       again with a fresh retry budget. Runs on its own; a
                       dry run only counts them.
  --clean-documents    delete the hidden vectors that failed or interrupted
                       document loads left in existing chats, at most 20
                       loads per chat and run. Runs on its own.

With DATABASE_URL the chat lock is a Postgres advisory lock shared with the
API, so this command skips any chat the API is answering. Without it (SQLite)
every --apply run first takes the maintenance lock exclusively
(backend/checkpointer.py: "<checkpoints file>.maint.lock"), which the API
holds shared while it runs: with the API up it refuses (exit 1) and changes
nothing. Dry runs only read and take no lock. Within a run, pruning still
deletes per thread in one write transaction, and expiry still goes through
the API's delete (sessions_store.delete_chat), which keeps a chat marked
until every part of it is gone.
"""

import argparse
import logging
import os
import sqlite3
import sys
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

from backend import sessions_store
from backend.checkpointer import database_url, describe_target, take_maintenance_lock
from backend.documents import ChatDocuments
from backend.guardrails.output import describe_error, describe_failure
from backend.json_store import StoreError
from backend.thread_lock import ThreadBusy, ThreadLock, holding, thread_locks

logger = logging.getLogger(__name__)

# The installed SqliteSaver's tables (langgraph-checkpoint-sqlite 3.0.3).
# Pruning writes to them directly, so it refuses to run on anything else.
SCHEMA = {
    "checkpoints": [
        "thread_id", "checkpoint_ns", "checkpoint_id", "parent_checkpoint_id", "type", "checkpoint", "metadata",
    ],
    "writes": ["thread_id", "checkpoint_ns", "checkpoint_id", "task_id", "idx", "channel", "type", "value"],
}


class SchemaMismatch(Exception):
    pass


@dataclass
class Result:
    action: str  # prune | expire | finish
    thread_id: str
    status: str  # pruned, expired, finished_interrupted (would_* in a dry run), skipped_*, failed
    rows: int = 0
    bytes: int = 0
    detail: str = ""


def connect(path: Path, *, apply: bool) -> sqlite3.Connection | None:
    """The checkpoint database, read-only for a dry run; None if it does not
    exist (it is never created here). Transactions are explicit."""
    path = Path(path)
    if not path.exists():
        return None
    mode = "rw" if apply else "ro"
    return sqlite3.connect(f"{path.resolve().as_uri()}?mode={mode}", uri=True, isolation_level=None, timeout=5)


def check_schema(conn: sqlite3.Connection) -> None:
    for table, columns in SCHEMA.items():
        found = [row[1] for row in conn.execute(f"PRAGMA table_info({table})")]
        if found != columns:
            raise SchemaMismatch(f"table {table}: expected columns {columns}, found {found}")


# ── Checkpoint pruning ───────────────────────────────────────────────────────

_OLDER = "thread_id = ? AND checkpoint_ns = ? AND checkpoint_id < ?"


def _prune_thread(conn: sqlite3.Connection, thread_id: str, ns: str, apply: bool) -> Result:
    if apply:
        conn.execute("BEGIN IMMEDIATE")  # no checkpoint can be added meanwhile
    try:
        (latest,) = conn.execute(
            "SELECT MAX(checkpoint_id) FROM checkpoints WHERE thread_id = ? AND checkpoint_ns = ?",
            (thread_id, ns),
        ).fetchone()
        args = (thread_id, ns, latest)
        c_rows, c_bytes = conn.execute(
            "SELECT COUNT(*), COALESCE(SUM(COALESCE(length(checkpoint), 0) + COALESCE(length(metadata), 0)), 0)"
            f" FROM checkpoints WHERE {_OLDER}", args,
        ).fetchone()
        w_rows, w_bytes = conn.execute(
            f"SELECT COUNT(*), COALESCE(SUM(COALESCE(length(value), 0)), 0) FROM writes WHERE {_OLDER}", args,
        ).fetchone()
        if apply:
            conn.execute(f"DELETE FROM writes WHERE {_OLDER}", args)
            conn.execute(f"DELETE FROM checkpoints WHERE {_OLDER}", args)
            conn.execute("COMMIT")
    except BaseException:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        raise
    return Result("prune", thread_id, "pruned" if apply else "would_prune", c_rows + w_rows, c_bytes + w_bytes)


def prune_checkpoints(conn: sqlite3.Connection, *, apply: bool, locks: ThreadLock = thread_locks) -> list[Result]:
    """Every thread with more than one checkpoint, down to its latest."""
    groups = conn.execute(
        "SELECT thread_id, checkpoint_ns FROM checkpoints GROUP BY thread_id, checkpoint_ns"
        " HAVING COUNT(*) > 1 ORDER BY thread_id, checkpoint_ns"
    ).fetchall()
    results = []
    for thread_id, ns in groups:
        try:
            with holding(locks, thread_id):
                results.append(_prune_thread(conn, thread_id, ns, apply))
        except ThreadBusy:
            results.append(Result("prune", thread_id, "skipped_busy"))
        except Exception as e:
            logger.error("pruning thread %s failed: %s", thread_id, describe_error(e))
            results.append(Result("prune", thread_id, "failed", detail=describe_error(e)))
    return results


def checkpoint_size(conn: sqlite3.Connection | None, thread_id: str) -> tuple[int, int]:
    """(rows, bytes) a thread has in the checkpoint database."""
    if conn is None:
        return 0, 0
    c = conn.execute(
        "SELECT COUNT(*), COALESCE(SUM(COALESCE(length(checkpoint), 0) + COALESCE(length(metadata), 0)), 0)"
        " FROM checkpoints WHERE thread_id = ?", (thread_id,),
    ).fetchone()
    w = conn.execute(
        "SELECT COUNT(*), COALESCE(SUM(COALESCE(length(value), 0)), 0) FROM writes WHERE thread_id = ?",
        (thread_id,),
    ).fetchone()
    return c[0] + w[0], c[1] + w[1]


def delete_thread(conn: sqlite3.Connection | None, thread_id: str) -> None:
    """SqliteSaver.delete_thread, on this process's connection."""
    if conn is None:
        return
    conn.execute("BEGIN IMMEDIATE")
    try:
        conn.execute("DELETE FROM checkpoints WHERE thread_id = ?", (thread_id,))
        conn.execute("DELETE FROM writes WHERE thread_id = ?", (thread_id,))
        conn.execute("COMMIT")
    except BaseException:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        raise


# ── Chat expiry ──────────────────────────────────────────────────────────────

_OUTCOMES = {"gone": "skipped_gone", "changed": "skipped_changed"}


def _locked_delete(action: str, sid: str, done: str, locks: ThreadLock,
                   delete: Callable[[Callable[[], bool]], dict], size: tuple[int, int]) -> Result:
    """delete(still_held) under the chat's lock; a busy chat is skipped. An
    unavailable lock (Postgres down, no free lock connection) or a lock lost
    midway is a failure for this chat only: its mark, if any, stays and the
    next run finishes it."""
    try:
        with holding(locks, sid) as token:
            result = delete(lambda: locks.write_allowed(sid, token))
    except ThreadBusy:
        return Result(action, sid, "skipped_busy")
    except StoreError:
        raise  # sessions.json itself: stop the run, not just this chat
    except Exception as e:
        logger.error("deleting chat %s failed: %s", sid, describe_error(e))
        return Result(action, sid, "failed", detail=describe_error(e))
    outcome = result["outcome"]
    if outcome == "failed":
        # Partial: the chat stays marked (hidden) and the next run retries it.
        return Result(action, sid, "failed", *size, detail="failed: " + ", ".join(result["failed"]))
    status = done if outcome == "deleted" else _OUTCOMES[outcome]
    return Result(action, sid, status, *size)


def expire_chats(
    sessions_path: Path,
    *,
    ttl_days: float,
    now: datetime,
    apply: bool,
    conn: sqlite3.Connection | None = None,
    locks: ThreadLock = thread_locks,
    delete_vectors: Callable[[str], bool] | None = None,
    delete_checkpoint: Callable[[str], None] | None = None,
    forget_memory_for: Callable[[str, str], None] | None = None,
    size_of: Callable[[str], tuple[int, int]] | None = None,
) -> list[Result]:
    """First, deletes a crash left half done ("expiring": memory kept;
    "deleting", the user's own delete: memory forgotten too), whatever the
    TTL. Then, if ttl_days > 0, chats whose last activity is older than it,
    with their memory kept."""
    if apply and delete_vectors is None:
        from backend.vector_store import delete_session_vectors as delete_vectors  # connects to Qdrant
    if apply and forget_memory_for is None:
        from backend.memory.consolidate import forget_session as forget_memory_for
    if delete_checkpoint is None:
        def delete_checkpoint(thread_id: str) -> None:
            delete_thread(conn, thread_id)
    if size_of is None:
        def size_of(thread_id: str) -> tuple[int, int]:
            return checkpoint_size(conn, thread_id)

    sessions = sessions_store.load(sessions_path)
    results = []

    for sid, record in sessions.items():
        mark = record.get("status")
        if mark not in sessions_store.MARKS:
            continue
        size = size_of(sid)
        if not apply:
            results.append(Result("finish", sid, "would_finish", *size, detail=mark))
            continue
        owner = record.get("user_id")
        forget = (lambda sid=sid, owner=owner: forget_memory_for(owner, sid)) if mark == sessions_store.DELETING else None
        results.append(_locked_delete("finish", sid, "finished_interrupted", locks,
            lambda still_held, sid=sid, mark=mark, forget=forget: sessions_store.delete_chat(
                sid, path=sessions_path, mark=mark, resume=True, delete_vectors=delete_vectors,
                delete_checkpoint=delete_checkpoint, forget_memory=forget, still_held=still_held,
            ), size))

    if ttl_days <= 0:
        return results
    cutoff = now - timedelta(days=ttl_days)
    for sid, record in sessions.items():
        if sessions_store.is_marked(record):
            continue
        last = sessions_store.last_activity(record)
        if last is None or last > cutoff:
            continue
        idle = f"idle {(now - last).days} d, last active {last.isoformat(timespec='seconds')}"
        size = size_of(sid)
        if not apply:
            results.append(Result("expire", sid, "would_expire", *size, detail=idle))
            continue
        seen = record.get("last_active")
        results.append(_locked_delete("expire", sid, "expired", locks,
            lambda still_held, sid=sid, seen=seen: sessions_store.delete_chat(
                sid, path=sessions_path, mark=sessions_store.EXPIRING, expect_last_active=seen,
                delete_vectors=delete_vectors, delete_checkpoint=delete_checkpoint, still_held=still_held,
            ), size))
    return results


# ── Postgres (DATABASE_URL) ──────────────────────────────────────────────────
# Expiry only. Pruning is not implemented for Postgres: channel values live in
# checkpoint_blobs, shared between checkpoints, so "keep the latest row" is not
# safe there (see README).

PG_PRUNE_REFUSED = "pruning is not supported on Postgres yet; nothing was changed (use --expire-chats)"

_PG_SIZE = """
SELECT
  (SELECT count(*) FROM checkpoints WHERE thread_id = %(t)s)
  + (SELECT count(*) FROM checkpoint_blobs WHERE thread_id = %(t)s)
  + (SELECT count(*) FROM checkpoint_writes WHERE thread_id = %(t)s) AS rows,
  (SELECT coalesce(sum(octet_length(checkpoint::text) + octet_length(metadata::text)), 0)
     FROM checkpoints WHERE thread_id = %(t)s)
  + (SELECT coalesce(sum(octet_length(blob)), 0) FROM checkpoint_blobs WHERE thread_id = %(t)s)
  + (SELECT coalesce(sum(octet_length(blob)), 0) FROM checkpoint_writes WHERE thread_id = %(t)s) AS bytes
"""


def pg_checkpoint_size(conn, thread_id: str) -> tuple[int, int]:
    """(rows, bytes) a thread has in the three PostgresSaver tables; 0 before
    the app has ever created them."""
    if not conn.execute("SELECT to_regclass('checkpoints') IS NOT NULL AS ready").fetchone()["ready"]:
        return 0, 0
    row = conn.execute(_PG_SIZE, {"t": thread_id}).fetchone()
    return int(row["rows"]), int(row["bytes"])


def expire_on_postgres(url: str, sessions_path: Path, *, ttl_days: float, now: datetime, apply: bool,
                       connect: Callable[..., object], **kwargs) -> list[Result]:
    """expire_chats with checkpoints deleted by PostgresSaver.delete_thread.
    Never runs setup(): this command does not create or migrate tables. A dry
    run's session is read-only, so it cannot write even by mistake."""
    from langgraph.checkpoint.postgres import PostgresSaver
    from psycopg.rows import dict_row

    with connect(url, autocommit=True, prepare_threshold=0, row_factory=dict_row) as conn:
        if not apply:
            conn.execute("SET default_transaction_read_only = on")
        saver = PostgresSaver(conn)
        return expire_chats(
            sessions_path, ttl_days=ttl_days, now=now, apply=apply,
            size_of=lambda sid: pg_checkpoint_size(conn, sid), delete_checkpoint=saver.delete_thread, **kwargs,
        )


# ── Command ──────────────────────────────────────────────────────────────────

def vacuum(conn: sqlite3.Connection) -> str:
    """VACUUM rewrites the whole file and blocks every writer meanwhile, so
    it only runs when no one else is using the database right now."""
    conn.execute("PRAGMA busy_timeout = 1000")
    busy, _, _ = conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
    if busy:
        return "skipped: database in use"
    try:
        conn.execute("VACUUM")
    except sqlite3.OperationalError as e:
        if "locked" in str(e) or "busy" in str(e):
            return "skipped: database in use"
        raise
    return "done"


def _file_bytes(path: Path) -> int:
    return sum(p.stat().st_size for p in (path, path.with_name(path.name + "-wal")) if p.exists())


def summary(results: list[Result]) -> str:
    def count(*statuses: str) -> int:
        return sum(1 for r in results if r.status in statuses)

    pruned = [r for r in results if r.status in ("pruned", "would_prune")]
    return (
        f"pruned {len(pruned)} threads ({sum(r.rows for r in pruned)} rows, {sum(r.bytes for r in pruned)} bytes)"
        f" · expired {count('expired', 'would_expire')}"
        f" · finished interrupted {count('finished_interrupted', 'would_finish')}"
        f" · skipped busy {count('skipped_busy')} · skipped changed {count('skipped_changed')}"
        f" · failed {count('failed')}"
    )


def retry_abandoned_memory(*, apply: bool) -> int:
    """Count the abandoned memory turns, or (apply) make them pending again.
    A dry run opens the memory database read-only and never migrates it."""
    from backend.memory import store

    path = Path(store.DB_PATH)
    if not apply:
        if not path.exists():
            print(f"no memory database at {path}: nothing to retry")
            return 0
        conn = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True, timeout=5)
        try:
            columns = {row[1] for row in conn.execute("PRAGMA table_info(turn_log)")}
            count = 0 if "abandoned_at" not in columns else conn.execute(
                "SELECT COUNT(*) FROM turn_log WHERE abandoned_at IS NOT NULL AND consolidated = 0"
            ).fetchone()[0]
        finally:
            conn.close()
        print(f"DRY RUN (nothing is changed; add --apply): {count} abandoned memory turn(s) in {path}")
        return 0
    count = store.reset_abandoned_turns()
    print(f"APPLY: {count} abandoned memory turn(s) in {path} are pending again")
    return 0


def clean_documents(sessions_path: Path, *, apply: bool, locks: ThreadLock = thread_locks) -> list[Result]:
    """What failed or interrupted loads left, chat by chat, each under its
    lock: a chat that is loading or answering is skipped. Vectors of a ready
    document, or from before the registry, are never touched. A dry run takes
    no lock, so it may count a load that is still running."""
    from backend import indexing  # connects to Qdrant

    results = []
    for sid, record in sessions_store.load(sessions_path).items():
        if sessions_store.is_marked(record) or "documents" not in record:
            continue
        try:
            if apply:
                with holding(locks, sid) as token:
                    chat = ChatDocuments(sid, record["user_id"], token, path=sessions_path, locks=locks)
                    count = indexing.sweep(chat, chat.check)
            else:
                count = len(set().union(*indexing.leftovers(sid, record["documents"])))
        except ThreadBusy:
            results.append(Result("clean", sid, "skipped_busy"))
        except StoreError:
            raise
        except Exception as e:
            logger.error("clearing up chat %s failed: %s", sid, describe_failure(e))
            results.append(Result("clean", sid, "failed", detail=describe_failure(e)))
        else:
            if count:
                results.append(Result("clean", sid, "cleaned" if apply else "would_clean", detail=f"{count} load(s)"))
    return results


def _report(results: list[Result]) -> None:
    for r in results:
        print(f"{r.action:<7} {r.status:<21} {r.thread_id}  rows={r.rows} bytes={r.bytes}"
              + (f"  {r.detail}" if r.detail else ""))


def main(argv: list[str] | None = None, *, now: datetime | None = None,
         pg_connect: Callable[..., object] | None = None) -> int:
    """Exit code. A sessions.json that is damaged or cannot be used stops the
    run: before anything is opened, or at once if it happens midway."""
    try:
        return _run(argv, now=now, pg_connect=pg_connect)
    except StoreError as e:
        logger.error("refusing to run: %s", describe_error(e))
        print(f"refusing to run: {e}")
        return 1


def _run(argv: list[str] | None, *, now: datetime | None, pg_connect: Callable[..., object] | None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m backend.maintenance",
        description="Prune checkpoint history and expire idle chats. A dry run unless --apply.",
    )
    parser.add_argument("--prune-checkpoints", action="store_true", help="keep only each thread's latest checkpoint")
    parser.add_argument("--expire-chats", action="store_true", help="delete chats idle for CHAT_TTL_DAYS")
    parser.add_argument("--apply", action="store_true", help="change data (default: dry run)")
    parser.add_argument("--vacuum", action="store_true", help="with --apply: VACUUM checkpoints.db afterwards")
    parser.add_argument(
        "--retry-abandoned-memory", action="store_true",
        help="make memory turns that consolidation gave up on pending again",
    )
    parser.add_argument(
        "--clean-documents", action="store_true", help="delete hidden vectors left by failed document loads",
    )
    args = parser.parse_args(argv)
    if args.retry_abandoned_memory:
        if args.prune_checkpoints or args.expire_chats or args.vacuum or args.clean_documents:
            parser.error("--retry-abandoned-memory runs on its own")
        return retry_abandoned_memory(apply=args.apply)
    if args.clean_documents and (args.prune_checkpoints or args.expire_chats or args.vacuum):
        parser.error("--clean-documents runs on its own")
    if not (args.clean_documents or args.prune_checkpoints or args.expire_chats):
        parser.error("choose --prune-checkpoints and/or --expire-chats")
    if args.vacuum and not args.apply:
        parser.error("--vacuum needs --apply")
    url = database_url()
    if url and args.vacuum:
        parser.error("--vacuum is for SQLite only; Postgres autovacuum reclaims space")
    sessions_path = Path(os.environ.get("PAPEER_SESSIONS_FILE", "sessions.json"))
    if args.expire_chats or args.clean_documents:
        sessions_store.load(sessions_path)  # refuse now, before pruning or expiring anything
    # The chat lock, chosen now that the environment is loaded: Postgres (shared
    # with the API) with DATABASE_URL. An unusable one stops here; no fallback.
    thread_locks.configure(connect=pg_connect)

    checkpoints_path = Path(os.environ.get("PAPEER_CHECKPOINTS_FILE", "checkpoints.db"))
    ttl_days = float(os.environ.get("CHAT_TTL_DAYS", "0"))
    mode = "APPLY" if args.apply else "DRY RUN (nothing is changed; add --apply)"
    if url and args.clean_documents:
        print(f"{mode}: documents of {sessions_path}")
        return _clean(sessions_path, args.apply)
    if url:
        if args.prune_checkpoints:
            logger.error("refusing to run: %s", PG_PRUNE_REFUSED)
            print(f"refusing to run: {PG_PRUNE_REFUSED}")
            return 1
        import psycopg

        print(f"{mode}: Postgres {describe_target(url)}, {sessions_path}, CHAT_TTL_DAYS={ttl_days:g}")
        results = expire_on_postgres(
            url, sessions_path, ttl_days=ttl_days, now=now or datetime.now(timezone.utc),
            apply=args.apply, connect=pg_connect or psycopg.connect,
        )
        _report(results)
        print(summary(results))
        return 1 if any(r.status == "failed" for r in results) else 0
    print(f"{mode}: {checkpoints_path}, {sessions_path}, CHAT_TTL_DAYS={ttl_days:g}")

    # Destructive SQLite maintenance needs the exclusive maintenance lock,
    # taken before SQLite is opened; the API holds it shared while it runs.
    # Dry runs only read, and take no lock.
    maintenance_fd = None
    if args.apply:
        maintenance_fd = take_maintenance_lock(checkpoints_path, exclusive=True)
        if maintenance_fd is None:
            message = (f"refused: the API (or another maintenance run) is using {checkpoints_path}; "
                       "stop it first. Nothing was changed.")
            logger.error(message)
            print(message)
            return 1
    try:
        if args.clean_documents:
            return _clean(sessions_path, args.apply)
        return _run_sqlite(args, checkpoints_path, sessions_path, ttl_days, now)
    finally:
        if maintenance_fd is not None:
            os.close(maintenance_fd)


def _clean(sessions_path: Path, apply: bool) -> int:
    results = clean_documents(sessions_path, apply=apply)
    _report(results)
    failed = sum(r.status == "failed" for r in results)
    print(f"documents: {sum(r.status in ('cleaned', 'would_clean') for r in results)} chat(s) with leftovers, "
          f"{sum(r.status == 'skipped_busy' for r in results)} skipped busy, {failed} failed")
    return 1 if failed else 0


def _run_sqlite(args: argparse.Namespace, checkpoints_path: Path, sessions_path: Path,
                ttl_days: float, now: datetime | None) -> int:
    size_before = _file_bytes(checkpoints_path)
    conn = connect(checkpoints_path, apply=args.apply)
    results: list[Result] = []
    try:
        if conn is not None:
            try:
                check_schema(conn)
            except SchemaMismatch as e:
                logger.error("refusing to run: %s", e)
                print(f"refusing to run: {e}")
                return 1
        if args.prune_checkpoints:
            if conn is None:
                print(f"no checkpoint database at {checkpoints_path}: nothing to prune")
            else:
                results += prune_checkpoints(conn, apply=args.apply)
        if args.expire_chats:
            results += expire_chats(
                sessions_path, ttl_days=ttl_days, now=now or datetime.now(timezone.utc),
                apply=args.apply, conn=conn,
            )
        _report(results)
        if args.vacuum and conn is not None:
            if any(r.status in ("pruned", "expired", "finished_interrupted") for r in results):
                print(f"vacuum: {vacuum(conn)}")
            else:
                print("vacuum: skipped: nothing was deleted")
    finally:
        if conn is not None:
            conn.close()
    print(summary(results))
    print(f"checkpoint file: {size_before} bytes before, {_file_bytes(checkpoints_path)} bytes after")
    return 1 if any(r.status == "failed" for r in results) else 0


if __name__ == "__main__":
    from dotenv import load_dotenv

    load_dotenv()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    sys.exit(main())
