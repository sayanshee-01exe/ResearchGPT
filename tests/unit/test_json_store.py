"""backend/json_store.py: what counts as a missing, damaged or unreachable
store, what a write leaves behind when it fails at each step, and one lock
file for every writer. The processes here are real ones."""

import errno
import fcntl
import io
import json
import multiprocessing
import os
import stat
import time

import pytest

from backend import json_store as store

SECRET = "PRIVATE-RECORD"


def check(key, record):
    return isinstance(record.get("n"), int)


def put(key, n):
    return lambda records: records.__setitem__(key, {"n": n})


@pytest.fixture
def path(tmp_path):
    """A store with one record, in a folder of its own."""
    file = tmp_path / "data" / "store.json"
    file.parent.mkdir()
    store.update(file, put("a", 1), check)
    return file


def names(path):
    return sorted(p.name for p in path.parent.iterdir())


# ── Missing, damaged, unreachable ────────────────────────────────────────────

def test_a_missing_file_is_an_empty_store_and_the_first_save_creates_it(tmp_path):
    path = tmp_path / "store.json"
    assert store.load(path, check) == {} and not path.exists()
    old = os.umask(0)  # even then the file is private
    try:
        store.update(path, put("a", 1), check)
    finally:
        os.umask(old)
    assert store.load(path, check) == {"a": {"n": 1}}
    for name in ("store.json", "store.json.lock"):
        assert stat.S_IMODE((tmp_path / name).stat().st_mode) == 0o600


@pytest.mark.parametrize("raw", [
    b"", b" ", b'{"a": {"n": 1}, "' + SECRET.encode(), b'{"a": {"n": 1, "x": "\xff\xfe"}}', b"[" * 200_000,
    b"[]", b"null", b'"text"', b'{"a": {"n": 1}, "b": "' + SECRET.encode() + b'"}',
    b'{"a": {"n": 1}, "b": {"n": "' + SECRET.encode() + b'"}}', b'{"a": {"n": 1}, "a": {"n": 2}}',
], ids=["zero-bytes", "blank", "cut-short", "not-utf8", "too-deep", "list", "null", "string", "record-not-an-object",
        "malformed-record", "duplicate-key"])
def test_a_damaged_file_is_refused_and_never_written_to(path, raw):
    path.write_bytes(raw)
    called = []
    for use in (lambda: store.load(path, check), lambda: store.update(path, called.append, check)):
        with pytest.raises(store.CorruptStore) as e:
            use()
        assert SECRET not in str(e.value) and str(path.parent) not in str(e.value)
    assert called == [] and path.read_bytes() == raw
    assert names(path) == ["store.json", "store.json.lock"]


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores file permissions")
@pytest.mark.parametrize("target, mode", [("file", 0), ("folder", 0)])
def test_no_permission_is_unavailable_not_missing(path, target, mode):
    before, blocked = path.read_bytes(), path if target == "file" else path.parent
    allowed = stat.S_IMODE(blocked.stat().st_mode)
    blocked.chmod(mode)
    try:
        for use in (lambda: store.load(path, check), lambda: store.update(path, put("b", 2), check)):
            with pytest.raises(store.StoreUnavailable):
                use()
    finally:
        blocked.chmod(allowed)
    assert path.read_bytes() == before


def test_a_missing_folder_or_a_folder_in_its_place_is_unavailable(tmp_path):
    for path in (tmp_path / "unmounted" / "store.json", tmp_path):
        with pytest.raises(store.StoreUnavailable):
            store.load(path, check)
    assert not (tmp_path / "unmounted").exists()


# ── Writes that fail ─────────────────────────────────────────────────────────

def full_disk(*args, **kwargs):
    raise OSError(errno.ENOSPC, "No space left on device", "/secret/folder/store.json")


def full_file(fd, mode):
    os.close(fd)
    file = io.BytesIO()
    file.write = full_disk
    return file


@pytest.mark.parametrize("owner, step, failure", [
    (store.tempfile, "mkstemp", full_disk), (store.os, "fdopen", full_file),
    (store.os, "fsync", full_disk), (store.os, "replace", full_disk)], ids=["create", "write", "fsync", "replace"])
def test_a_failure_before_the_replacement_keeps_the_old_file(path, monkeypatch, owner, step, failure):
    before = path.read_bytes()
    with monkeypatch.context() as m:
        m.setattr(owner, step, failure)
        with pytest.raises(store.StoreUnavailable) as e:
            store.update(path, put("b", 2), check)
    assert "/secret/folder" not in str(e.value)
    assert path.read_bytes() == before and names(path) == ["store.json", "store.json.lock"]
    store.update(path, put("b", 2), check)  # the lock was released


@pytest.mark.parametrize("code, outcome", [(errno.EIO, store.StoreNotDurable), (errno.EINVAL, None)])
def test_a_folder_sync_failure_is_reported_as_changed_but_unconfirmed(path, monkeypatch, code, outcome):
    real = os.fsync

    def fsync(fd):
        if stat.S_ISDIR(os.fstat(fd).st_mode):
            raise OSError(code, os.strerror(code))
        real(fd)

    monkeypatch.setattr(store.os, "fsync", fsync)
    if outcome is None:  # this filesystem cannot sync a folder: nothing more to do
        store.update(path, put("b", 2), check)
    else:
        with pytest.raises(outcome, match="was replaced"):
            store.update(path, put("b", 2), check)
    assert store.load(path, check) == {"a": {"n": 1}, "b": {"n": 2}}  # the change is there
    assert names(path) == ["store.json", "store.json.lock"]


def test_a_record_that_could_not_be_read_back_is_never_saved(path):
    before = path.read_bytes()
    with pytest.raises(ValueError):
        store.update(path, put("b", "not a number"), check)
    assert path.read_bytes() == before


def _die_before_replacing(path):
    store.os.replace = lambda *args: os._exit(9)
    store.update(path, put("b", 2), check)


def test_a_process_killed_mid_write_leaves_the_old_file_and_no_lock(path):
    before = path.read_bytes()
    process = multiprocessing.get_context("spawn").Process(target=_die_before_replacing, args=(path,))
    process.start()
    process.join(60)
    assert process.exitcode == 9 and path.read_bytes() == before
    store.update(path, put("c", 3), check)
    assert set(store.load(path, check)) == {"a", "c"}


# ── The lock ─────────────────────────────────────────────────────────────────

def _hold_lock(lock, ready, done):
    with open(lock, "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        ready.set()
        done.wait(60)


def test_waiting_for_another_process_is_bounded(path, monkeypatch):
    monkeypatch.setattr(store, "LOCK_WAIT_S", 0.3)
    ctx = multiprocessing.get_context("spawn")
    ready, done = ctx.Event(), ctx.Event()
    holder = ctx.Process(target=_hold_lock, args=(f"{path}.lock", ready, done))
    holder.start()
    try:
        assert ready.wait(60)
        before, start, called = path.read_bytes(), time.monotonic(), []
        with pytest.raises(store.StoreUnavailable, match="busy"):
            store.update(path, called.append, check)
        assert time.monotonic() - start < 5 and called == [] and path.read_bytes() == before
        assert store.load(path, check) == {"a": {"n": 1}}  # reading needs no lock
    finally:
        done.set()
        holder.join(60)
    store.update(path, put("b", 2), check)
    assert store._mutex.acquire(timeout=0) and store._mutex.release() is None


def test_one_lock_file_is_held_through_every_step_of_every_save(path, monkeypatch):
    lock, seen = path.with_name("store.json.lock"), []
    inodes = {lock.stat().st_ino}

    def spy(name):
        real = getattr(os, name)

        def call(*args):
            with open(lock) as other, pytest.raises(BlockingIOError):
                fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
            seen.append(name)
            return real(*args)
        return call

    for name in ("fsync", "replace"):
        monkeypatch.setattr(store.os, name, spy(name))
    data = {path.stat().st_ino}
    for n in range(3):
        store.update(path, put("a", n), check)
        inodes.add(lock.stat().st_ino)
        data.add(path.stat().st_ino)
    assert seen == ["fsync", "replace", "fsync"] * 3  # file, swap, folder
    assert len(inodes) == 1 and len(data) > 1  # the data file is a new one each time, the lock never


# ── Links ────────────────────────────────────────────────────────────────────

def test_links_to_one_file_keep_pointing_at_it_and_share_its_lock(path, tmp_path, monkeypatch):
    link = tmp_path / "link.json"
    link.symlink_to(path)
    monkeypatch.chdir(path.parent)
    for n, alias in enumerate((link, "store.json", path)):
        store.update(alias, put(f"k{n}", n), check)
    assert link.is_symlink() and set(json.loads(path.read_text())) == {"a", "k0", "k1", "k2"}
    assert names(path) == ["store.json", "store.json.lock"] and not (tmp_path / "link.json.lock").exists()


def test_a_link_planted_as_the_lock_file_is_not_followed(path, tmp_path):
    victim, lock = tmp_path / "victim", path.with_name("store.json.lock")
    lock.unlink()
    lock.symlink_to(victim)
    with pytest.raises(store.StoreUnavailable):
        store.update(path, put("b", 2), check)
    assert not victim.exists()
