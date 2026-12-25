"""backend/sessions_store.py: sessions.json shared by the API and maintenance."""

import json
import multiprocessing
from datetime import datetime, timezone

import pytest

from backend import json_store
from backend import sessions_store as store


def write(path, sessions):
    path.write_text(json.dumps(sessions), encoding="utf-8")


@pytest.mark.parametrize("record", [
    {"id": "other"}, {"user_id": None}, {"created_at": 7}, {"status": True}, {"is_named": "yes"}, ["not", "a", "record"]])
def test_a_malformed_chat_refuses_the_file_for_reads_and_every_change(tmp_path, record):
    path = tmp_path / "sessions.json"
    write(path, {"live": {"id": "live", "user_id": "u"}, "bad": record})
    before = path.read_bytes()
    for use in (lambda: store.load(path), lambda: store.touch(path, "live"),
                lambda: store.update(path, lambda s: s.clear()), lambda: run_delete(path)):
        with pytest.raises(json_store.CorruptStore):
            use()
    assert path.read_bytes() == before


def test_load_takes_a_missing_file_as_empty_and_tags_legacy_records(tmp_path):
    path = tmp_path / "sessions.json"
    assert store.load(path) == {}
    write(path, {"a": {"id": "a", "name": "Old", "created_at": "2025-01-01T10:00:00"}})
    assert store.load(path)["a"]["user_id"] == store.LEGACY_OWNER


def test_last_activity_falls_back_to_created_at_and_otherwise_never_expires():
    assert store.last_activity({"last_active": "2026-03-01T00:00:00+00:00", "created_at": "2020-01-01T00:00:00"}) \
        == datetime(2026, 3, 1, tzinfo=timezone.utc)
    naive = store.last_activity({"created_at": "2026-03-01T12:00:00"})
    assert naive == datetime(2026, 3, 1, 12, 0).astimezone(timezone.utc)  # local time, as the API wrote it
    assert store.last_activity({}) is None
    assert store.last_activity({"created_at": "garbage"}) is None


def test_save_is_atomic_and_leaves_no_temp_files(tmp_path, monkeypatch):
    path = tmp_path / "sessions.json"
    write(path, {"a": {"id": "a", "user_id": "u"}})

    def boom(sessions):
        sessions["b"] = {"id": "b"}
        raise RuntimeError("fn failed")

    with pytest.raises(RuntimeError):
        store.update(path, boom)
    assert set(store.load(path)) == {"a"}  # nothing saved

    def failing_replace(src, dst):
        raise OSError("disk full")

    monkeypatch.setattr(json_store.os, "replace", failing_replace)
    with pytest.raises(json_store.StoreUnavailable):
        store.update(path, lambda s: s.__setitem__("c", {"id": "c"}))
    assert set(store.load(path)) == {"a"}  # the old file is whole
    assert sorted(p.name for p in tmp_path.iterdir()) == ["sessions.json", "sessions.json.lock"]


def test_touch_is_false_for_a_missing_or_marked_record(tmp_path):
    path = tmp_path / "sessions.json"
    write(path, {
        "live": {"id": "live", "user_id": "u"},
        "exp": {"id": "exp", "user_id": "u", "status": store.EXPIRING},
        "del": {"id": "del", "user_id": "u", "status": store.DELETING},
    })
    assert store.touch(path, "live", "2026-01-01T00:00:00+00:00") is True
    assert store.touch(path, "missing") is False
    assert store.touch(path, "exp") is False
    assert store.touch(path, "del") is False
    sessions = store.load(path)
    assert sessions["live"]["last_active"] == "2026-01-01T00:00:00+00:00"
    assert "last_active" not in sessions["exp"] and "last_active" not in sessions["del"]
    assert "missing" not in sessions  # never created


def _add_many(path, prefix, n):
    for i in range(n):
        store.update(path, lambda s, i=i: s.__setitem__(f"{prefix}{i}", {"id": f"{prefix}{i}", "user_id": "u"}))


def test_two_processes_updating_the_same_file_lose_nothing(tmp_path):
    path = tmp_path / "sessions.json"
    ctx = multiprocessing.get_context("spawn")
    workers = [ctx.Process(target=_add_many, args=(path, prefix, 50)) for prefix in ("a", "b")]
    for w in workers:
        w.start()
    for w in workers:
        w.join(60)
        assert w.exitcode == 0
    assert len(store.load(path)) == 100


# ── C2c: a delete keeps its mark until every part has succeeded ──────────────

PARTS = ["papers", "checkpoint", "memory"]


def run_delete(path, fail=(), resume=False, calls=None):
    calls = [] if calls is None else calls

    def part(name, result=None):
        def step(*args):
            calls.append(name)
            if name in fail:
                raise RuntimeError(f"{name} store down")
            return result
        return step

    return store.delete_chat(
        "s1", path=path, mark=store.DELETING, resume=resume,
        delete_vectors=part("papers", True), delete_checkpoint=part("checkpoint"),
        forget_memory=part("memory"),
    )


@pytest.mark.parametrize("failing", PARTS)
def test_any_failed_part_keeps_the_mark_and_a_resumed_retry_finishes(tmp_path, caplog, failing):
    path = tmp_path / "sessions.json"
    write(path, {"s1": {"user_id": "u", "last_active": "2026-01-01T00:00:00+00:00"}})
    calls = []
    result = run_delete(path, fail={failing}, calls=calls)
    assert result["outcome"] == "failed" and result["failed"] == [failing]
    assert calls == PARTS  # every part is still attempted
    assert store.load(path)["s1"]["status"] == store.DELETING  # kept, hidden
    assert f"delete of session s1 left marked (deleting): failed parts {failing}" in caplog.text
    assert run_delete(path)["outcome"] == "gone"  # a plain second delete does not touch it
    retry = run_delete(path, resume=True)
    assert retry["outcome"] == "deleted"
    assert store.load(path) == {}
    assert run_delete(path, resume=True)["outcome"] == "gone"  # and is idempotent afterwards


def test_a_lost_lock_mid_delete_keeps_the_mark(tmp_path):
    path = tmp_path / "sessions.json"
    write(path, {"s1": {"user_id": "u"}})
    held = iter([True, True, False])
    with pytest.raises(store.LockLost):
        store.delete_chat("s1", path=path, mark=store.DELETING, still_held=lambda: next(held),
                          delete_vectors=lambda s: True, delete_checkpoint=lambda s: None)
    assert store.load(path)["s1"]["status"] == store.DELETING
