"""The bridge's one way to reach the desk: HTTP to the running server.

`DeskHttp` is a Protocol so the suite can put the real FastAPI app behind it through starlette's
`TestClient`, and the production adapter is stdlib `urllib` — no new dependency for a process
whose whole job is a handful of JSON requests to localhost.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol
from urllib.parse import urlsplit

#: Hosts plain `http` may name. The login body carries the principal's secret, so anywhere
#: else needs TLS.
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


class DeskUnreachable(Exception):
    """The desk did not answer at all — distinct from an answer that was a refusal."""


class UnsafeDeskUrl(ValueError):
    """A URL the bridge refuses to send a secret to."""


@dataclass(frozen=True)
class HttpReply:
    status: int
    content_type: str
    body: bytes

    def json(self) -> object:
        return json.loads(self.body.decode("utf-8"))

    def detail(self) -> str:
        """The server's own reason, for a refusal a model will read."""
        try:
            parsed = self.json()
        except (ValueError, UnicodeDecodeError):
            return self.body.decode("utf-8", errors="replace")[:500]
        if isinstance(parsed, dict) and "detail" in parsed:
            return str(parsed["detail"])
        return json.dumps(parsed)[:500]


class DeskHttp(Protocol):
    def request(
        self,
        method: str,
        path: str,
        *,
        body: Mapping[str, object] | None = None,
        bearer: str | None = None,
    ) -> HttpReply: ...


def check_desk_url(url: str) -> str:
    """Return the URL without a trailing slash, or refuse one that would leak the secret."""
    parts = urlsplit(url)
    if parts.scheme not in {"http", "https"} or not parts.hostname:
        raise UnsafeDeskUrl(f"Not an http(s) URL: {url!r}")
    if parts.scheme == "http" and parts.hostname not in LOOPBACK_HOSTS:
        raise UnsafeDeskUrl(
            f"Plain http is only allowed to a loopback host, not {parts.hostname!r}; use https"
        )
    return url.rstrip("/")


class UrllibDesk:
    """`DeskHttp` over the standard library."""

    def __init__(self, base_url: str, timeout_s: float) -> None:
        self.base_url = check_desk_url(base_url)
        self.timeout_s = timeout_s

    def request(
        self,
        method: str,
        path: str,
        *,
        body: Mapping[str, object] | None = None,
        bearer: str | None = None,
    ) -> HttpReply:
        headers = {"Accept": "application/json, image/jpeg"}
        data: bytes | None = None
        if body is not None:
            data = json.dumps(dict(body)).encode("utf-8")
            headers["Content-Type"] = "application/json"
        if bearer is not None:
            headers["Authorization"] = f"Bearer {bearer}"
        request = urllib.request.Request(
            self.base_url + path, data=data, headers=headers, method=method
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                return HttpReply(
                    status=int(response.status),
                    content_type=str(response.headers.get("Content-Type", "")),
                    body=response.read(),
                )
        except urllib.error.HTTPError as error:
            return HttpReply(
                status=int(error.code),
                content_type=str(error.headers.get("Content-Type", "")),
                body=error.read(),
            )
        except (urllib.error.URLError, TimeoutError, OSError) as error:
            raise DeskUnreachable(f"The desk at {self.base_url} did not answer: {error}") from error
