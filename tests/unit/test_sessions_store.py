"""backend/sessions_store.py: sessions.json shared by the API and maintenance."""

import json
import multiprocessing
from datetime import datetime, timezone

import pytest

from backend import sessions_store as store


def write(path, sessions):
    path.write_text(json.dumps(sessions), encoding="utf-8")


def test_load_tolerates_missing_or_broken_files_and_tags_legacy_records(tmp_path):
    path = tmp_path / "sessions.json"
    assert store.load(path) == {}
    path.write_text("{not json", encoding="utf-8")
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

    monkeypatch.setattr(store.os, "replace", failing_replace)
    with pytest.raises(OSError):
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
