"""Unit tests for backend.config — fail-loud environment configuration."""

import importlib

import pytest

VALID_SECRET = "x" * 32


def load_config(monkeypatch, secret):
    """Reload backend.config with JWT_SECRET set to `secret` (None = unset).

    dotenv is stubbed out so the developer's real .env cannot leak into the
    test and mask a missing-variable case.
    """
    monkeypatch.setattr("dotenv.load_dotenv", lambda *args, **kwargs: False)
    if secret is None:
        monkeypatch.delenv("JWT_SECRET", raising=False)
    else:
        monkeypatch.setenv("JWT_SECRET", secret)
    import backend.config

    return importlib.reload(backend.config)


def test_reads_jwt_secret_from_environment(monkeypatch):
    config = load_config(monkeypatch, VALID_SECRET)
    assert config.JWT_SECRET == VALID_SECRET


def test_raises_when_jwt_secret_missing(monkeypatch):
    with pytest.raises(RuntimeError, match="JWT_SECRET"):
        load_config(monkeypatch, None)


def test_raises_when_jwt_secret_blank(monkeypatch):
    with pytest.raises(RuntimeError, match="JWT_SECRET"):
        load_config(monkeypatch, "   ")


def test_raises_when_jwt_secret_too_short(monkeypatch):
    with pytest.raises(RuntimeError, match="32"):
        load_config(monkeypatch, "short-secret")


def test_jwt_algorithm_and_expiry_defaults(monkeypatch):
    config = load_config(monkeypatch, VALID_SECRET)
    assert config.JWT_ALGORITHM == "HS256"
    assert config.JWT_EXPIRY_DAYS == 7


def test_error_message_explains_how_to_fix(monkeypatch):
    with pytest.raises(RuntimeError) as excinfo:
        load_config(monkeypatch, None)
    message = str(excinfo.value)
    assert ".env" in message
    assert "token_urlsafe" in message


def _memory_config(env: dict) -> list[str]:
    """Import backend.memory in a fresh interpreter so the reload cannot leak
    into modules that already copied the old values. dotenv is stubbed, as in
    load_config, so the developer's .env cannot fill in what `env` leaves out."""
    import os
    import subprocess
    import sys

    code = (
        "import dotenv; dotenv.load_dotenv = lambda *a, **k: False; "
        "from backend import memory; "
        "print(repr(memory.MEMORY_QDRANT_TIMEOUT_S), repr(memory.MEMORY_EMBED_TIMEOUT_S))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], env={**os.environ, **env},
        capture_output=True, text=True, check=True,
    )
    return result.stdout.split()


def test_memory_timeouts_default_to_two_seconds(monkeypatch):
    monkeypatch.delenv("MEMORY_QDRANT_TIMEOUT_S", raising=False)
    monkeypatch.delenv("MEMORY_EMBED_TIMEOUT_S", raising=False)
    assert _memory_config({}) == ["2", "2.0"]


def test_memory_timeouts_come_from_environment():
    assert _memory_config({"MEMORY_QDRANT_TIMEOUT_S": "8", "MEMORY_EMBED_TIMEOUT_S": "4.5"}) == ["8", "4.5"]
