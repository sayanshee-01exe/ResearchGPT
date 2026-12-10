"""Unit tests for backend.auth — password hashing and JWT issue/verify."""

import datetime

import pytest

from backend import auth, config


# ── Password hashing ─────────────────────────────────────────────────────────

def test_hash_is_not_plaintext_and_is_salted():
    first = auth.hash_password("correct horse battery staple")
    second = auth.hash_password("correct horse battery staple")
    assert "correct horse" not in first
    assert first != second, "each hash must use a fresh salt"


def test_verify_accepts_correct_password():
    hashed = auth.hash_password("s3cret-password")
    assert auth.verify_password("s3cret-password", hashed) is True


def test_verify_rejects_wrong_password():
    hashed = auth.hash_password("s3cret-password")
    assert auth.verify_password("not-the-password", hashed) is False


def test_verify_returns_false_on_malformed_hash():
    assert auth.verify_password("anything", "not-a-bcrypt-hash") is False


def test_password_at_72_bytes_is_accepted():
    password = "a" * 72
    assert auth.verify_password(password, auth.hash_password(password)) is True


def test_password_over_72_bytes_is_rejected():
    with pytest.raises(ValueError, match="72"):
        auth.hash_password("a" * 73)


def test_multibyte_password_measured_in_bytes_not_characters():
    # 25 emoji = 100 UTF-8 bytes but only 25 characters; bcrypt counts bytes.
    with pytest.raises(ValueError, match="72"):
        auth.hash_password("🔒" * 25)


def test_long_password_cannot_be_truncated_to_impersonate():
    """bcrypt silently ignores bytes past 72; rejecting long input prevents
    'first 72 chars match' from being a valid login."""
    base = "a" * 72
    hashed = auth.hash_password(base)
    with pytest.raises(ValueError):
        auth.verify_password(base + "totally-different-suffix", hashed)


# ── JWT ──────────────────────────────────────────────────────────────────────

def test_token_roundtrip_returns_user_id():
    token = auth.make_token("user-123")
    assert auth.decode_token(token) == "user-123"


def test_token_carries_expiry():
    import jwt

    token = auth.make_token("user-123")
    claims = jwt.decode(token, config.JWT_SECRET, algorithms=[config.JWT_ALGORITHM])
    assert claims["sub"] == "user-123"
    expires = datetime.datetime.fromtimestamp(claims["exp"], datetime.UTC)
    remaining = (expires - datetime.datetime.now(datetime.UTC)).total_seconds()
    expected = config.JWT_EXPIRY_DAYS * 86400
    assert expected - 60 < remaining <= expected


def test_expired_token_is_rejected():
    token = auth.make_token("user-123", expires_delta=datetime.timedelta(seconds=-1))
    assert auth.decode_token(token) is None


def test_tampered_token_is_rejected():
    token = auth.make_token("user-123")
    assert auth.decode_token(token[:-4] + "AAAA") is None


def test_token_signed_with_another_secret_is_rejected():
    import jwt

    forged = jwt.encode({"sub": "admin"}, "a-different-secret-value", algorithm="HS256")
    assert auth.decode_token(forged) is None


def test_unsigned_alg_none_token_is_rejected():
    """The classic JWT bypass: alg=none must never be accepted."""
    import jwt

    forged = jwt.encode({"sub": "admin"}, key="", algorithm="none")
    assert auth.decode_token(forged) is None


def test_garbage_token_is_rejected():
    assert auth.decode_token("not.a.token") is None
    assert auth.decode_token("") is None
