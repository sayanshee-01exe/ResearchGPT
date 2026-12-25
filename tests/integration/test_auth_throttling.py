"""Login and signup limits: they hold under parallel requests, count only what
they should, never lock an account for its owner elsewhere, and answer the
same for accounts that exist and accounts that do not."""

import logging
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

from backend import auth, json_store
from backend.guardrails import admission, auth_throttle, ratelimit

EMAIL, PASSWORD, WRONG = "ada@example.com", "hunter2-password", "wrong-password"
HOME, AWAY = "203.0.113.5", "198.51.100.9"
PROXY = "100.64.0.7"


class Env:
    """The API with a fake clock and a password check that costs nothing."""

    def __init__(self, api, clock):
        self.api, self.clock, self.checks, self.during_check = api, clock, [], lambda password: None

    def checkpw(self, password, password_hash):
        self.checks.append(password_hash)
        self.during_check(password)
        return password == PASSWORD.encode() and password_hash != auth.DUMMY_HASH.encode()

    def post(self, path, body, peer, headers):
        client = TestClient(self.api.app, client=(peer, 50000), raise_server_exceptions=False)
        return client.post(f"/api/auth/{path}", json=body, headers=headers)

    def login(self, password=WRONG, email=EMAIL, peer=HOME, headers=None):
        return self.post("login", {"email": email, "password": password}, peer, headers)

    def signup(self, email=EMAIL, peer=AWAY, headers=None):
        return self.post("signup", {"email": email, "name": "Ada", "password": PASSWORD}, peer, headers)


@pytest.fixture
def env(tmp_path, monkeypatch):
    from backend import api, users

    monkeypatch.setattr(users, "USERS_FILE", tmp_path / "users.json")
    now = [1000.0]
    for limiter in (ratelimit.login_pairs, ratelimit.login_addresses, ratelimit.login_requests, ratelimit.signups):
        monkeypatch.setattr(limiter, "clock", lambda: now[0])
    monkeypatch.setattr(users, "hash_password", lambda password: "$2b$12$stored")
    env = Env(api, now)
    monkeypatch.setattr(auth.bcrypt, "checkpw", env.checkpw)
    assert env.signup().status_code == 201
    return env


@pytest.fixture
def proxied(monkeypatch):
    networks, header = auth_throttle.proxy_settings("100.64.0.0/10", "X-Real-IP")
    monkeypatch.setattr(auth_throttle, "TRUSTED_PROXIES", networks)
    monkeypatch.setattr(auth_throttle, "CLIENT_IP_HEADER", header)


def recorded(limiter):
    return sum(len(events) for events in limiter._events.values())


# ── Login limits ─────────────────────────────────────────────────────────────

def test_ten_wrong_passwords_block_that_address_but_not_the_owner_elsewhere(env):
    assert [env.login().status_code for _ in range(10)] == [401] * 10
    env.clock[0] += 300
    refused = env.login(PASSWORD)  # even the right one: a refusal tells nothing
    assert refused.status_code == 429 and refused.headers["Retry-After"] == "600"
    assert "Try again in 600 s" in refused.json()["detail"]
    assert len(env.checks) == 10  # refused before the password is looked at
    assert env.login(PASSWORD, peer=AWAY).status_code == 200


def test_refused_attempts_never_extend_the_wait(env):
    for _ in range(10):
        env.login()
    env.clock[0] += 1
    assert [env.login().status_code for _ in range(12)] == [429] * 12  # more than the limit itself
    for left in range(899, 0, -100):
        env.clock[0] = 1900 - left
        assert env.login().headers["Retry-After"] == str(left)
    env.clock[0] = 1900
    assert env.login(PASSWORD).status_code == 200


def test_one_address_is_limited_across_accounts(env, monkeypatch):
    monkeypatch.setattr(auth_throttle, "LOGIN_IP_FAILURES", 4)
    assert [env.login(email=f"u{i}@example.com").status_code for i in range(6)] == [401] * 4 + [429] * 2
    assert recorded(ratelimit.login_pairs) == 4  # the refused ones left nothing behind


def test_the_account_key_uses_the_normalized_email_and_stores_no_address_or_email(env, monkeypatch):
    monkeypatch.setattr(auth_throttle, "LOGIN_FAILURES", 2)
    for email in (EMAIL, f"  {EMAIL.upper()} "):
        env.login(email=email)
    assert env.login().status_code == 429
    [key] = ratelimit.login_pairs._events
    assert len(key) == 16 and isinstance(key, bytes)


def test_parallel_wrong_logins_never_check_more_than_the_limit(env, monkeypatch):
    # Or admission, which comes first, would turn most of the burst away itself.
    monkeypatch.setattr(admission, "JSON_PER_KEY", 30)
    monkeypatch.setattr(admission, "JSON_ANONYMOUS", 30)
    env.during_check = lambda password: threading.Event().wait(0.03)
    with ThreadPoolExecutor(30) as pool:
        codes = sorted(pool.map(lambda _: env.login().status_code, range(30)))
    assert codes == [401] * 10 + [429] * 20 and len(env.checks) == 10


# ── Refunds ──────────────────────────────────────────────────────────────────

def test_a_success_returns_its_own_attempt_and_no_other(env):
    env.login(), env.login()
    inside, finish = threading.Event(), threading.Event()

    def slow_success(password):
        if password == PASSWORD.encode():
            inside.set()
            assert finish.wait(5)

    env.during_check = slow_success
    with ThreadPoolExecutor(1) as pool:
        success = pool.submit(env.login, PASSWORD)
        assert inside.wait(5)
        env.login()  # a failure while the success is still being checked
        assert recorded(ratelimit.login_pairs) == 4
        finish.set()
        assert success.result().status_code == 200
    assert recorded(ratelimit.login_pairs) == recorded(ratelimit.login_addresses) == 3


def test_a_storage_failure_is_a_503_that_is_not_a_wrong_password(env, monkeypatch):
    from backend import users

    good = users.USERS_FILE.read_bytes()
    users.USERS_FILE.write_bytes(b"{")
    for _ in range(15):
        response = env.login(PASSWORD)
        assert response.status_code == 503 and response.json()["code"] == "service_unavailable"
    users.USERS_FILE.write_bytes(good)
    assert recorded(ratelimit.login_pairs) == recorded(ratelimit.login_addresses) == 0
    assert env.login(PASSWORD).status_code == 200


def test_refunded_logins_are_still_bounded(env, monkeypatch):
    """Successes and storage failures come back; the work they cost does not."""
    monkeypatch.setattr(auth_throttle, "LOGIN_IP_FAILURES", 3)
    codes = [env.login(PASSWORD).status_code for _ in range(14)]
    assert codes == [200] * 12 + [429] * 2 and len(env.checks) == 12


# ── Signup ───────────────────────────────────────────────────────────────────

def test_every_signup_attempt_counts_created_or_not(env, monkeypatch):
    monkeypatch.setattr(auth_throttle, "SIGNUP_PER_HOUR", 4)
    emails = ["a@example.com", EMAIL, "b@example.com", "c@example.com", "d@example.com", EMAIL]
    responses = [env.signup(email, peer=HOME) for email in emails]
    assert [r.status_code for r in responses] == [201, 409, 201, 201, 429, 429]
    assert responses[-1].headers["Retry-After"] == "3600"
    assert env.signup("e@example.com", peer="192.0.2.1").status_code == 201


def test_signup_storage_failures_are_503_and_still_counted(env, monkeypatch):
    def busy(*args):
        raise json_store.StoreUnavailable("users.json is busy")

    monkeypatch.setattr(auth_throttle, "SIGNUP_PER_HOUR", 2)
    monkeypatch.setattr(json_store, "update", busy)
    assert [env.signup("n@example.com", peer=HOME).status_code for _ in range(3)] == [503, 503, 429]


# ── Account enumeration (reduced, not prevented: signup still answers 409) ───

def test_unknown_accounts_cost_a_password_check_and_look_the_same(env):
    known, unknown = env.login(), env.login(email="nobody@example.com")
    assert (known.status_code, known.content, known.headers.get("www-authenticate")) == (
        unknown.status_code, unknown.content, unknown.headers.get("www-authenticate"))
    assert known.status_code == 401
    assert env.checks == [b"$2b$12$stored", auth.DUMMY_HASH.encode()]
    for email in (EMAIL, "nobody@example.com"):
        for _ in range(9):
            env.login(email=email)
    assert env.login().content == env.login(email="nobody@example.com").content  # both 429


def test_the_dummy_hash_is_a_real_one_with_the_same_work_factor():
    real = auth.bcrypt.hashpw(b"x", auth.bcrypt.gensalt()).decode()
    assert auth.DUMMY_HASH[:7] == real[:7] and len(auth.DUMMY_HASH) == len(real)
    assert auth.bcrypt.checkpw(b"anything", auth.DUMMY_HASH.encode()) is False  # valid salt: no ValueError


# ── Client address ───────────────────────────────────────────────────────────

@pytest.mark.parametrize("header", ["X-Forwarded-For", "X-Real-IP"])
def test_rotating_a_forged_header_does_not_escape_the_limit(env, header):
    codes = [env.login(headers={header: f"192.0.2.{i}"}).status_code for i in range(12)]
    assert codes == [401] * 10 + [429] * 2


def test_clients_behind_the_trusted_proxy_are_limited_apart(env, proxied):
    for _ in range(10):
        assert env.login(peer=PROXY, headers={"X-Real-IP": HOME}).status_code == 401
    assert env.login(PASSWORD, peer=PROXY, headers={"X-Real-IP": HOME}).status_code == 429
    assert env.login(PASSWORD, peer=PROXY, headers={"X-Real-IP": AWAY}).status_code == 200


@pytest.mark.parametrize("peer, headers", [(PROXY, {}), (PROXY, {"X-Real-IP": "junk"}), (HOME, {"X-Real-IP": AWAY})],
                         ids=["missing", "malformed", "not-the-proxy"])
def test_an_unknown_address_is_refused_never_unlimited(env, proxied, caplog, peer, headers):
    caplog.set_level(logging.DEBUG, logger="backend")
    for call in (env.login, env.signup):
        response = call(email="new@example.com", peer=peer, headers=headers)
        assert response.status_code == 503 and response.json() == env.api.UNAVAILABLE_BODY
    assert env.checks == [] and "new@example.com" not in caplog.text


# ── Capacity ─────────────────────────────────────────────────────────────────

def test_a_full_table_refuses_new_clients_and_forgets_nobody(env, monkeypatch):
    for _ in range(10):
        env.login()
    monkeypatch.setattr(ratelimit, "MAX_KEYS", 3)
    for i in range(20):
        env.login(email=f"flood{i}@example.com", peer=AWAY)
    assert len(ratelimit.login_pairs._events) == 3
    checked = len(env.checks)
    newcomer = env.login(PASSWORD, peer="192.0.2.1")
    assert newcomer.status_code == 503 and newcomer.json() == env.api.UNAVAILABLE_BODY
    assert newcomer.headers["Retry-After"] == "900" and len(env.checks) == checked
    assert env.login(PASSWORD).status_code == 429  # the limited client is still limited
    env.clock[0] += 900
    assert env.login(PASSWORD, peer="192.0.2.1").status_code == 200
