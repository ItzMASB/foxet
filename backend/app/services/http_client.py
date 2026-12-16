"""IPv4-forced httpx client factories and non-empty exception formatting."""

from __future__ import annotations

from typing import Optional

import httpx

from app.config import FOXET_USER_AGENT


def format_exception_message(exc: BaseException) -> str:
    """Format an exception reliably so blank str(exc) timeouts still report their class name."""
    cls_name = type(exc).__name__
    text = str(exc).strip()
    if text:
        return f"{cls_name}: {text}"
    return cls_name


def build_default_headers(extra: Optional[dict[str, str]] = None) -> dict[str, str]:
    """Build default HTTP headers carrying both User-Agent and Wikimedia Api-User-Agent."""
    merged = {
        "User-Agent": FOXET_USER_AGENT,
        "Api-User-Agent": FOXET_USER_AGENT,
    }
    if extra:
        merged.update(extra)
    return merged


def create_ipv4_async_client(
    *,
    timeout: float = 20.0,
    headers: Optional[dict[str, str]] = None,
    follow_redirects: bool = True,
) -> httpx.AsyncClient:
    """Build an httpx.AsyncClient bound to IPv4 (0.0.0.0) to avoid stalled IPv6 routes."""
    merged_headers = build_default_headers(headers)
    transport = httpx.AsyncHTTPTransport(local_address="0.0.0.0")
    return httpx.AsyncClient(
        timeout=timeout,
        follow_redirects=follow_redirects,
        headers=merged_headers,
        transport=transport,
    )


def create_ipv4_sync_client(
    *,
    timeout: float = 20.0,
    headers: Optional[dict[str, str]] = None,
    follow_redirects: bool = True,
) -> httpx.Client:
    """Build a synchronous httpx.Client bound to IPv4 (0.0.0.0)."""
    merged_headers = build_default_headers(headers)
    transport = httpx.HTTPTransport(local_address="0.0.0.0")
    return httpx.Client(
        timeout=timeout,
        follow_redirects=follow_redirects,
        headers=merged_headers,
        transport=transport,
    )
