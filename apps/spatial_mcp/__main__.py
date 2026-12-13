"""`python3 -m apps.spatial_mcp` — what an MCP client's server config launches."""

from __future__ import annotations

import sys

from apps.spatial_mcp.desk_client import UnsafeDeskUrl, UrllibDesk
from apps.spatial_mcp.protocol import McpServer
from apps.spatial_mcp.tools import DeskBridge
from core.config import Settings


def main() -> int:
    settings = Settings()
    try:
        http = UrllibDesk(settings.mcp_desk_url, settings.mcp_http_timeout_s)
    except UnsafeDeskUrl as error:
        print(f"spatial-mcp: {error}", file=sys.stderr)
        return 2
    secret = None if settings.mcp_secret is None else settings.mcp_secret.get_secret_value()
    bridge = DeskBridge(http=http, principal_id=settings.mcp_principal_id, secret=secret)
    print(f"spatial-mcp: serving desk at {http.base_url} over stdio", file=sys.stderr)
    McpServer(bridge).serve(sys.stdin.buffer, sys.stdout.buffer)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
