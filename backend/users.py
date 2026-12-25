"""User records persisted to users.json, through backend/json_store.py: a
damaged file is refused, never read as "no accounts", and signups in separate
processes neither lose nor duplicate an account. Every lookup still reads the
whole file, so it needs a real database before it grows large.
"""

import os
import uuid
from datetime import datetime
from pathlib import Path

from backend import json_store
from backend.auth import hash_password, verify_password

USERS_FILE = Path(os.environ.get("PAPEER_USERS_FILE", "users.json"))

PUBLIC_FIELDS = ("id", "email", "name", "created_at")


class EmailAlreadyRegistered(Exception):
    """Raised when signing up with an email that already exists."""


# ── Persistence ──────────────────────────────────────────────────────────────

def _valid(user_id: str, user: dict) -> bool:
    return user.get("id") == user_id and json_store.strings(
        user, required=("email", "password_hash"), optional=("name", "created_at"))


def _load() -> dict:
    return json_store.load(USERS_FILE, _valid)


def _normalize(email: str) -> str:
    return email.strip().lower()


def public_view(user: dict) -> dict:
    """Strip password_hash — use this for anything that leaves the server."""
    return {field: user[field] for field in PUBLIC_FIELDS if field in user}


# ── Public API ───────────────────────────────────────────────────────────────

def create_user(email: str, name: str, password: str) -> dict:
    email = _normalize(email)
    password_hash = hash_password(password)
    user = {
        "id": str(uuid.uuid4()),
        "email": email,
        "name": name.strip() or email.split("@")[0],
        "password_hash": password_hash,
        "created_at": datetime.now().isoformat(),
    }

    def add(users: dict) -> None:
        if any(_normalize(u["email"]) == email for u in users.values()):
            raise EmailAlreadyRegistered(email)
        users[user["id"]] = user

    json_store.update(USERS_FILE, add, _valid)  # the check and the save are one step
    return public_view(user)


def get_user_by_email(email: str) -> dict | None:
    email = _normalize(email)
    for user in _load().values():
        if _normalize(user["email"]) == email:
            return user
    return None


def get_user_by_id(user_id: str) -> dict | None:
    return _load().get(user_id)


def authenticate(email: str, password: str) -> dict | None:
    """Return the public user record on success, None on any failure."""
    user = get_user_by_email(email)
    if user is None:
        return None
    try:
        if not verify_password(password, user["password_hash"]):
            return None
    except ValueError:
        # Over-length password: a failed login, not a server error.
        return None
    return public_view(user)
