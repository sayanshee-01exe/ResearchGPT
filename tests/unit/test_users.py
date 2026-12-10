"""Unit tests for backend.users — the users.json store."""

import json

import pytest


@pytest.fixture
def users(tmp_path, monkeypatch):
    """backend.users pointed at a temporary users.json."""
    from backend import users as users_module

    monkeypatch.setattr(users_module, "USERS_FILE", tmp_path / "users.json")
    return users_module


def test_create_user_returns_record_without_password_hash(users):
    user = users.create_user("Ada@Example.com ", "Ada Lovelace", "hunter2-password")
    assert user["email"] == "ada@example.com", "email should be normalized"
    assert user["name"] == "Ada Lovelace"
    assert "id" in user and "created_at" in user
    assert "password_hash" not in user, "public record must never leak the hash"


def test_created_user_is_persisted_and_findable(users):
    users.create_user("ada@example.com", "Ada", "hunter2-password")
    found = users.get_user_by_email("ada@example.com")
    assert found is not None
    assert found["password_hash"].startswith("$2")


def test_lookup_is_case_insensitive(users):
    users.create_user("ada@example.com", "Ada", "hunter2-password")
    assert users.get_user_by_email("ADA@EXAMPLE.COM") is not None


def test_duplicate_email_raises(users):
    users.create_user("ada@example.com", "Ada", "hunter2-password")
    with pytest.raises(users.EmailAlreadyRegistered):
        users.create_user("ADA@example.com", "Impostor", "another-password")


def test_password_is_hashed_on_disk_never_stored_plaintext(users):
    users.create_user("ada@example.com", "Ada", "hunter2-password")
    raw = users.USERS_FILE.read_text(encoding="utf-8")
    assert "hunter2-password" not in raw
    assert json.loads(raw), "file should be valid JSON"


def test_authenticate_accepts_correct_credentials(users):
    users.create_user("ada@example.com", "Ada", "hunter2-password")
    assert users.authenticate("ada@example.com", "hunter2-password") is not None


def test_authenticate_rejects_wrong_password(users):
    users.create_user("ada@example.com", "Ada", "hunter2-password")
    assert users.authenticate("ada@example.com", "wrong-password") is None


def test_authenticate_rejects_unknown_email(users):
    assert users.authenticate("nobody@example.com", "hunter2-password") is None


def test_authenticate_rejects_overlong_password_without_crashing(users):
    """A >72-byte password must fail cleanly, not raise out of the endpoint."""
    users.create_user("ada@example.com", "Ada", "hunter2-password")
    assert users.authenticate("ada@example.com", "a" * 200) is None


def test_get_user_by_id(users):
    created = users.create_user("ada@example.com", "Ada", "hunter2-password")
    assert users.get_user_by_id(created["id"])["email"] == "ada@example.com"
    assert users.get_user_by_id("no-such-id") is None


def test_missing_file_is_treated_as_empty(users):
    assert users.get_user_by_email("ada@example.com") is None


def test_corrupt_file_is_treated_as_empty(users):
    users.USERS_FILE.write_text("{ not valid json", encoding="utf-8")
    assert users.get_user_by_email("ada@example.com") is None


def test_public_view_strips_hash(users):
    users.create_user("ada@example.com", "Ada", "hunter2-password")
    stored = users.get_user_by_email("ada@example.com")
    assert "password_hash" not in users.public_view(stored)
    assert users.public_view(stored)["email"] == "ada@example.com"
