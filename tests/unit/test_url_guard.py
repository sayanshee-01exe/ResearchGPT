"""Unit tests for the SSRF guard on user-supplied URLs."""

import pytest

from backend.url_guard import UnsafeUrl, validate_public_http_url


@pytest.fixture(autouse=True)
def public_dns(monkeypatch):
    """Resolve every host to a public address unless a test says otherwise."""
    monkeypatch.setattr("backend.url_guard.resolve_host", lambda host: ["93.184.216.34"])


def resolves_to(monkeypatch, *addresses):
    monkeypatch.setattr("backend.url_guard.resolve_host", lambda host: list(addresses))


# ── Schemes ──────────────────────────────────────────────────────────────────

@pytest.mark.parametrize(
    "url",
    [
        "file:///etc/passwd",
        "file:///Users/someone/ResearchGPT/.env",
        "ftp://example.com/paper.pdf",
        "data:text/html,<script>alert(1)</script>",
        "javascript:alert(1)",
        "gopher://example.com",
        "//example.com/no-scheme",
        "",
        "   ",
    ],
)
def test_non_http_schemes_are_rejected(url):
    with pytest.raises(UnsafeUrl):
        validate_public_http_url(url)


def test_http_and_https_are_allowed():
    assert validate_public_http_url("https://arxiv.org/abs/1706.03762")
    assert validate_public_http_url("http://example.com/paper")


# ── Address ranges ───────────────────────────────────────────────────────────

@pytest.mark.parametrize(
    "address",
    [
        "127.0.0.1",       # loopback
        "0.0.0.0",         # unspecified
        "10.0.0.5",        # private
        "172.16.4.4",      # private
        "192.168.1.10",    # private
        "169.254.169.254", # cloud metadata
        "::1",             # IPv6 loopback
        "fd00::1",         # IPv6 unique local
    ],
)
def test_internal_addresses_are_rejected(monkeypatch, address):
    resolves_to(monkeypatch, address)
    with pytest.raises(UnsafeUrl):
        validate_public_http_url("http://internal.example.com")


def test_literal_ip_addresses_are_checked_too(monkeypatch):
    resolves_to(monkeypatch, "169.254.169.254")
    with pytest.raises(UnsafeUrl):
        validate_public_http_url("http://169.254.169.254/latest/meta-data/")


def test_rejects_when_any_resolved_address_is_internal(monkeypatch):
    """A host resolving to both public and internal addresses must be refused."""
    resolves_to(monkeypatch, "93.184.216.34", "127.0.0.1")
    with pytest.raises(UnsafeUrl):
        validate_public_http_url("http://dns-rebind.example.com")


def test_unresolvable_host_is_rejected(monkeypatch):
    monkeypatch.setattr("backend.url_guard.resolve_host", lambda host: [])
    with pytest.raises(UnsafeUrl):
        validate_public_http_url("http://does-not-exist.example")


def test_missing_hostname_is_rejected():
    with pytest.raises(UnsafeUrl):
        validate_public_http_url("http:///nohost")


def test_error_message_is_user_facing():
    with pytest.raises(UnsafeUrl) as excinfo:
        validate_public_http_url("file:///etc/passwd")
    assert "http" in str(excinfo.value).lower()


# ── ArXiv ID validation (defense in depth for the arXiv fetchers) ────────────

@pytest.mark.parametrize(
    "bad_id",
    ["../../etc/passwd", "1706.03762/../../secret", "not-an-id", "", "1706.03762?x=1"],
)
def test_arxiv_id_validation_rejects_non_ids(bad_id):
    from backend.paper_loader import _check_arxiv_id

    with pytest.raises(ValueError):
        _check_arxiv_id(bad_id)


def test_arxiv_id_validation_accepts_a_real_id():
    from backend.paper_loader import _check_arxiv_id

    assert _check_arxiv_id("1706.03762") == "1706.03762"
