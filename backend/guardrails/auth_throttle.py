"""Login and signup limits per client address, checked before any password work.

Login counts failures: per account and address, and per address. An attempt is
recorded before bcrypt runs, so parallel guesses cannot pass the limit, and
taken back unless the password was wrong. There is no account-wide limit: it
would let anyone lock an owner out from anywhere. Every admitted login also
counts, for good, against a wider limit per address, so successes and storage
failures cannot buy unlimited bcrypt. Every admitted signup counts, whatever
its outcome.

Client address. The trust boundary is the socket peer:
- no RATE_TRUSTED_PROXIES: the peer is the client, and forwarding headers,
  which any client can send, are ignored;
- with it: the peer must be one of those proxies, and RATE_CLIENT_IP_HEADER,
  which the proxy must overwrite on every request, must hold one address.
Anything else raises AddressUnknown and the request is refused: never
admitted without a limit.
"""

import hashlib
import ipaddress
import logging
import os
import re
from collections.abc import Callable

from starlette.requests import Request

from backend.checkpointer import env_number
from backend.guardrails import ratelimit

logger = logging.getLogger(__name__)


def _limit(name: str, default: str) -> int:
    return int(env_number(name, default, minimum=1, maximum=10_000, integer=True))


LOGIN_FAILURES = _limit("RATE_LOGIN_FAILURES", "10")  # per account and address
LOGIN_IP_FAILURES = _limit("RATE_LOGIN_IP_FAILURES", "50")  # per address, any account
LOGIN_WINDOW_S = 15 * 60
LOGIN_REQUESTS_FACTOR = 4  # admitted logins per address: this many times LOGIN_IP_FAILURES
SIGNUP_PER_HOUR = _limit("RATE_SIGNUP_PER_HOUR", "20")  # per address
DIAGNOSTIC_EVERY_S = 300

Network = ipaddress.IPv4Network | ipaddress.IPv6Network
FORWARDING_HEADERS = ("x-forwarded-for", "x-real-ip", "forwarded")


def proxy_settings(proxies: str, header: str) -> tuple[tuple[Network, ...], str]:
    """The trusted proxy networks and the header they set; both or neither."""
    try:
        networks = tuple(ipaddress.ip_network(p.strip()) for p in proxies.split(",") if p.strip())
    except ValueError:
        raise RuntimeError("RATE_TRUSTED_PROXIES must be a comma-separated list of addresses or networks "
                           "(such as 10.0.0.0/8), never a wildcard") from None
    if any(n.prefixlen < 8 for n in networks):
        raise RuntimeError("RATE_TRUSTED_PROXIES has a network wider than /8: name the proxy's own network")
    header = header.strip()
    if bool(networks) != bool(header) or not re.fullmatch(r"[A-Za-z0-9-]*", header):
        raise RuntimeError("RATE_TRUSTED_PROXIES and RATE_CLIENT_IP_HEADER (one header name) must be set together")
    return networks, header


TRUSTED_PROXIES, CLIENT_IP_HEADER = proxy_settings(
    os.environ.get("RATE_TRUSTED_PROXIES", ""), os.environ.get("RATE_CLIENT_IP_HEADER", ""))


class AddressUnknown(Exception):
    """No address this request can be held to: it is refused (503)."""


def _diagnose(level: int, reason: str) -> None:
    """At most one line per reason every DIAGNOSTIC_EVERY_S. Reasons are fixed
    text: no address, header value or email."""
    if ratelimit.diagnostics.hit(reason, 1, DIAGNOSTIC_EVERY_S) is None:
        logger.log(level, "login and signup limits: %s", reason)


def _unknown(reason: str) -> AddressUnknown:
    _diagnose(logging.ERROR, f"refusing requests, {reason}")
    return AddressUnknown(reason)


def _parse(value: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    try:
        ip = ipaddress.ip_address(value)
    except ValueError:
        return None
    return getattr(ip, "ipv4_mapped", None) or ip  # ::ffff:192.0.2.1 is 192.0.2.1


def _group(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> str:
    """One client: an IPv4 address, or the /64 an IPv6 client picks from."""
    return str(ip) if ip.version == 4 else str(ipaddress.ip_network((int(ip) >> 64 << 64, 64)))


def _is_forwarded(peer: str, request: Request) -> bool:
    """Whether the peer may be an X-Forwarded-For entry (bare, "ip:port" or
    "[ip]:port"), put there by uvicorn's own proxy handling. Whom it was
    really talking to is then lost."""
    for entry in ",".join(request.headers.getlist("x-forwarded-for")).split(","):
        entry = entry.strip()
        host = entry[1:].partition("]")[0] if entry.startswith("[") else entry.partition(":")[0]
        if peer in (entry, host):
            return True
    return False


def client_address(request: Request) -> str:
    """The address this request counts against, or AddressUnknown."""
    peer = request.client.host if request.client else ""
    if not peer:
        raise _unknown("the connection has no peer address")
    if _is_forwarded(peer, request):
        raise _unknown("uvicorn may have replaced the peer address: run it with --no-proxy-headers")
    ip = _parse(peer)
    if not TRUSTED_PROXIES:
        if any(header in request.headers for header in FORWARDING_HEADERS):
            _diagnose(logging.WARNING, "forwarding headers are ignored without RATE_TRUSTED_PROXIES; "
                                       "if a proxy sends them, all its clients share one limit")
        return _group(ip) if ip else peer
    if ip is None or not any(ip in network for network in TRUSTED_PROXIES):
        raise _unknown("the peer is not in RATE_TRUSTED_PROXIES")
    values = request.headers.getlist(CLIENT_IP_HEADER)
    client = _parse(values[0].strip()) if len(values) == 1 else None
    if client is None:
        raise _unknown("the trusted proxy did not send exactly one address in RATE_CLIENT_IP_HEADER")
    return _group(client)


def _reserve(*rules) -> list[ratelimit.Reservation]:
    try:
        return ratelimit.reserve(*rules)
    except ratelimit.Limited as e:
        if e.full:
            _diagnose(logging.ERROR, "a table is full (RATE_LIMITER_MAX_KEYS); new clients are refused until it has room")
        raise


def login_attempt(request: Request, email: str) -> Callable[[], None]:
    """Admit one login for this (normalized) email, or raise AddressUnknown or
    ratelimit.Limited. Returns the refund, for any outcome but a wrong
    password. The account's existence plays no part."""
    address = client_address(request)
    pair = hashlib.blake2b(f"{address}\0{email}".encode("utf-8", "surrogatepass"), digest_size=16).digest()
    by_pair, by_address, _ = _reserve(
        (ratelimit.login_pairs, pair, LOGIN_FAILURES, LOGIN_WINDOW_S),
        (ratelimit.login_addresses, address, LOGIN_IP_FAILURES, LOGIN_WINDOW_S),
        (ratelimit.login_requests, address, LOGIN_IP_FAILURES * LOGIN_REQUESTS_FACTOR, LOGIN_WINDOW_S),
    )

    def refund() -> None:
        by_pair.refund()
        by_address.refund()

    return refund


def signup_attempt(request: Request) -> None:
    """Admit one signup, or raise AddressUnknown or ratelimit.Limited."""
    _reserve((ratelimit.signups, client_address(request), SIGNUP_PER_HOUR, 3600))
