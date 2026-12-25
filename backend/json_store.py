"""The one way to read and change a JSON data file (users.json, sessions.json):
one JSON object of records, {key: {...}}.

A file that does not exist is an empty store. One that exists but is empty,
cut short, not JSON or holds a malformed record is refused by every read and
write: never read as empty, repaired or overwritten.

update() holds an in-process lock, then flock on "<file>.lock", for the whole
read, change and write. The lock file is never deleted, and is not the data
file because a save replaces that one. Waiting is bounded, and only one store
is locked at a time. Saves are atomic, so load() needs no lock.

Paths come from the server's configuration, never from a request. Symlinks are
resolved first: a save replaces the file a link points at, and every link to
it shares its lock. One host and a local disk are assumed (README: Data files).
"""

import errno
import fcntl
import json
import logging
import os
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

Check = Callable[[str, dict], bool]  # is this (key, record) well formed?

LOCK_WAIT_S = 5.0
LOCK_POLL_S = 0.01
_mutex = threading.Lock()


class StoreError(Exception):
    """Messages name the file and the reason, never its folder or contents."""


class CorruptStore(StoreError):
    """The file exists but is not a valid store. It is left as it is."""


class StoreUnavailable(StoreError):
    """The file, its folder or its lock could not be used. Nothing changed."""


class StoreNotDurable(StoreError):
    """The change was made and is visible, but the disk did not confirm the
    replacement: a power cut could still undo it."""


def strings(record: dict, required: tuple[str, ...] = (), optional: tuple[str, ...] = ()) -> bool:
    return (all(isinstance(record.get(f), str) and record[f] for f in required)
            and all(isinstance(record.get(f, ""), str) for f in optional))


def load(path: Path, check: Check) -> dict:
    return _read(Path(os.path.realpath(path)), check)


def update(path: Path, fn: Callable[[dict], Any], check: Check) -> Any:
    """Load, let fn change the records in place, save; all under the lock.
    Returns fn's result. Raising in fn saves nothing."""
    path = Path(os.path.realpath(path))
    with _locked(path):
        records = _read(path, check)
        result = fn(records)
        if _malformed(records, check):  # a bug: once saved, it would lock everyone out
            raise ValueError(f"refusing to save a malformed record to {path.name}")
        _write(path, json.dumps(records, indent=2).encode("utf-8"))
        return result


def _reason(e: OSError) -> str:
    return e.strerror or type(e).__name__  # not str(e): it holds the full path


def _malformed(records: dict, check: Check) -> int:
    return sum(1 for key, record in records.items() if not (isinstance(record, dict) and check(key, record)))


def _no_duplicates(pairs: list[tuple[str, Any]]) -> dict:
    if len(dict(pairs)) != len(pairs):  # json would silently keep only the last
        raise ValueError("duplicate key")
    return dict(pairs)


def _read(path: Path, check: Check) -> dict:
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        if not os.path.isdir(path.parent):  # an unmounted volume is not a first start
            raise StoreUnavailable(f"{path.name}: its folder does not exist") from None
        return {}
    except OSError as e:
        raise StoreUnavailable(f"{path.name} cannot be read: {_reason(e)}") from None
    try:
        records = json.loads(raw.decode("utf-8"), object_pairs_hook=_no_duplicates)
    except (ValueError, RecursionError):  # from None: a JSONDecodeError carries the whole text
        raise CorruptStore(f"{path.name} is {'not valid JSON' if raw else 'empty'}") from None
    if not isinstance(records, dict):
        raise CorruptStore(f"{path.name} is not a JSON object of records")
    if malformed := _malformed(records, check):
        raise CorruptStore(f"{path.name} has {malformed} malformed record(s) out of {len(records)}")
    return records


def _write(path: Path, data: bytes) -> None:
    tmp = None
    try:
        fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)  # 0600 from the start
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException as e:
        if tmp is not None:
            try:
                Path(tmp).unlink(missing_ok=True)
            except OSError as left:
                logger.warning("could not remove a temporary copy of %s: %s", path.name, _reason(left))
        if isinstance(e, OSError):
            raise StoreUnavailable(f"{path.name} cannot be written: {_reason(e)}") from None
        raise
    _sync_folder(path)


def _sync_folder(path: Path) -> None:
    """Make the replacement itself durable, where the filesystem can."""
    try:
        fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError as e:
        if e.errno not in (errno.EINVAL, errno.ENOTSUP, errno.EOPNOTSUPP):
            raise StoreNotDurable(f"{path.name} was replaced, but not confirmed on disk: {_reason(e)}") from None


@contextmanager
def _locked(path: Path) -> Iterator[None]:
    deadline, fd = time.monotonic() + LOCK_WAIT_S, None
    if not _mutex.acquire(timeout=LOCK_WAIT_S):
        raise StoreUnavailable(f"{path.name} is busy")
    try:
        try:
            fd = os.open(path.with_name(path.name + ".lock"), os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
            while not _try_lock(fd):
                if time.monotonic() >= deadline:
                    raise StoreUnavailable(f"{path.name} is busy")
                time.sleep(LOCK_POLL_S)
        except OSError as e:
            raise StoreUnavailable(f"{path.name} cannot be locked: {_reason(e)}") from None
        yield
    finally:
        if fd is not None:
            fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)
        _mutex.release()


def _try_lock(fd: int) -> bool:
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except BlockingIOError:
        return False
