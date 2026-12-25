"""Whose address a login counts against, and the settings that decide it."""

import asyncio
import logging
import runpy

import pytest
from starlette.requests import Request
from uvicorn.config import Config

from backend.guardrails import auth_throttle
from backend.guardrails.auth_throttle import AddressUnknown, client_address, proxy_settings

PROXY = "100.64.0.7"


def scope(peer, *headers):
    return {"type": "http", "client": (peer, 1234) if peer else None, "scheme": "http",
            "headers": [(name.lower().encode(), value.encode()) for name, value in headers]}


def address(peer, *headers):
    return client_address(Request(scope(peer, *headers)))


@pytest.fixture
def proxied(monkeypatch):
    networks, header = proxy_settings("100.64.0.0/10, fd00::/8", "X-Real-IP")
    monkeypatch.setattr(auth_throttle, "TRUSTED_PROXIES", networks)
    monkeypatch.setattr(auth_throttle, "CLIENT_IP_HEADER", header)


# ── Without a proxy: the socket peer, whatever the headers say ───────────────

@pytest.mark.parametrize("peer, key", [
    ("203.0.113.5", "203.0.113.5"),
    ("::ffff:203.0.113.5", "203.0.113.5"),  # the same client on a dual-stack socket
    ("2001:db8:1:2:aaaa::1", "2001:db8:1:2::/64"),
    ("2001:db8:1:2:bbbb::9", "2001:db8:1:2::/64"),
    ("2001:db8:1:3::1", "2001:db8:1:3::/64"),
])
def test_addresses_are_normalized_and_ipv6_grouped(peer, key):
    assert address(peer) == key


@pytest.mark.parametrize("headers", [
    [("X-Real-IP", "198.51.100.1")],
    [("X-Forwarded-For", "198.51.100.1")],
    [("Forwarded", "for=198.51.100.1")],
    [("X-Forwarded-For", "198.51.100.1"), ("X-Forwarded-For", "198.51.100.2"), ("X-Real-IP", "junk")],
])
def test_forged_headers_are_ignored_without_a_trusted_proxy(headers):
    assert address("203.0.113.5", *headers) == "203.0.113.5"


def test_a_look_alike_forwarded_entry_is_not_the_peer():
    assert address("10.0.0.1", ("X-Forwarded-For", "110.0.0.12, 10.0.0.10")) == "10.0.0.1"


@pytest.mark.parametrize("entry", ["10.0.0.1", "6.6.6.6 , 10.0.0.1:443", "[10.0.0.1]:443"])
def test_a_peer_found_in_the_forwarded_header_is_refused(entry):
    with pytest.raises(AddressUnknown):
        address("10.0.0.1", ("X-Forwarded-For", entry))


def test_no_peer_address_is_refused():
    with pytest.raises(AddressUnknown):
        address(None)


# ── Behind a trusted proxy ───────────────────────────────────────────────────

@pytest.mark.parametrize("peer", [PROXY, f"::ffff:{PROXY}", "fd12::1"])
def test_the_proxys_header_names_the_client(proxied, peer):
    assert address(peer, ("X-Real-IP", " 198.51.100.1 ")) == "198.51.100.1"
    assert address(peer, ("X-Real-IP", "::ffff:198.51.100.1")) == "198.51.100.1"
    assert address(peer, ("X-Real-IP", "2001:db8::1")) == "2001:db8::/64"


@pytest.mark.parametrize("values", [
    [], [""], ["junk"], ["198.51.100.1:80"], ["198.51.100.1, 198.51.100.2"], ["198.51.100.0/24"],
    ["198.51.100.1", "198.51.100.1"], ["198.51.100.1", "198.51.100.2"], ["9" * 5000],
], ids=str)
def test_a_missing_malformed_or_repeated_header_is_refused(proxied, values):
    with pytest.raises(AddressUnknown):
        address(PROXY, *[("X-Real-IP", v) for v in values])


def test_a_direct_connection_cannot_use_the_proxys_header(proxied):
    for peer in ("203.0.113.5", "127.0.0.1", "testclient"):
        with pytest.raises(AddressUnknown):
            address(peer, ("X-Real-IP", "198.51.100.1"))


# ── uvicorn's own X-Forwarded-For handling ───────────────────────────────────

def through_uvicorn(proxy_headers, peer, *headers):
    seen = []

    async def app(scope, receive, send):
        try:
            seen.append(client_address(Request(scope)))
        except AddressUnknown:
            seen.append("refused")

    config = Config(app, proxy_headers=proxy_headers, forwarded_allow_ips="*", log_config=None)
    config.load()
    asyncio.run(config.loaded_app(scope(peer, *headers), None, None))
    return seen[0]


def test_a_peer_that_uvicorn_rewrote_is_refused_not_trusted_twice(proxied):
    """uvicorn, when it trusts the peer, puts an X-Forwarded-For entry in its
    place: a client could then pose as the proxy and name any address."""
    forged = [("X-Forwarded-For", PROXY), ("X-Real-IP", "198.51.100.1")]
    assert through_uvicorn(True, "203.0.113.5", *forged) == "refused"
    assert through_uvicorn(False, "203.0.113.5", *forged) == "refused"  # not the proxy
    assert through_uvicorn(False, PROXY, ("X-Forwarded-For", "198.51.100.1"), forged[1]) == "198.51.100.1"


def test_a_peer_that_uvicorn_rewrote_is_refused_without_a_proxy_too():
    forged = ("X-Forwarded-For", "198.51.100.1, 198.51.100.2")
    assert through_uvicorn(True, "203.0.113.5", forged) == "refused"
    assert through_uvicorn(False, "203.0.113.5", forged) == "203.0.113.5"


# ── Diagnostics ──────────────────────────────────────────────────────────────

def test_diagnostics_are_sanitized_and_do_not_flood(proxied, caplog):
    caplog.set_level(logging.DEBUG)
    for i in range(200):
        with pytest.raises(AddressUnknown):
            address(PROXY, ("X-Real-IP", f"forged-{i}\nline"))
    assert len(caplog.records) == 1 and "forged" not in caplog.text and PROXY not in caplog.text


def test_an_unconfigured_proxy_is_reported_once(caplog):
    for _ in range(5):
        address(PROXY, ("X-Real-IP", "198.51.100.1"))
    assert [r.levelname for r in caplog.records] == ["WARNING"] and "RATE_TRUSTED_PROXIES" in caplog.text


# ── Settings ─────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("proxies, header", [
    ("*", "X-Real-IP"), ("0.0.0.0/0", "X-Real-IP"), ("::/0", "X-Real-IP"), ("0.0.0.0/1,128.0.0.0/1", "X-Real-IP"),
    ("100.64.0.1/10", "X-Real-IP"), ("proxy.internal", "X-Real-IP"),
    ("100.64.0.0/10", ""), ("", "X-Real-IP"), ("100.64.0.0/10", "X Real IP"),
])
def test_unsafe_or_incomplete_proxy_settings_stop_startup(proxies, header):
    with pytest.raises(RuntimeError, match="RATE_"):
        proxy_settings(proxies, header)


@pytest.mark.parametrize("name", ["RATE_LOGIN_FAILURES", "RATE_LOGIN_IP_FAILURES", "RATE_SIGNUP_PER_HOUR"])
@pytest.mark.parametrize("value", ["0", "-1", "2.5", "many", "inf"])
def test_unusable_limits_stop_startup(monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    with pytest.raises(RuntimeError, match=name):
        runpy.run_path(auth_throttle.__file__)


def test_defaults():
    from backend.guardrails import ratelimit

    assert (auth_throttle.LOGIN_FAILURES, auth_throttle.LOGIN_IP_FAILURES, auth_throttle.LOGIN_WINDOW_S) == (10, 50, 900)
    assert (auth_throttle.SIGNUP_PER_HOUR, ratelimit.MAX_KEYS) == (20, 10_000)
    assert proxy_settings("", "") == ((), "")
