"""mcp_smoke.py — live smoke test client for filesystem_mcp_server.

Connects to a running server over streamable HTTP, initializes an MCP
session, lists tools and resources, calls list_files on resumes/, reads one
resume resource, and prints a compact summary.

Usage:

    python scripts/mcp_smoke.py [http://127.0.0.1:8765/mcp]
"""

from __future__ import annotations

import asyncio
import json
import sys

from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client
from pydantic import AnyUrl

DEFAULT_URL = "http://127.0.0.1:8765/mcp"


async def smoke(url: str) -> int:
    async with streamablehttp_client(url) as (read_stream, write_stream, _get_sid):
        async with ClientSession(read_stream, write_stream) as session:
            init = await session.initialize()
            print(f"[init]      server={init.serverInfo.name} "
                  f"protocol={init.protocolVersion}")

            tools = await session.list_tools()
            print(f"[tools]     {len(tools.tools)}: "
                  + ", ".join(sorted(t.name for t in tools.tools)))

            resources = await session.list_resources()
            uris = sorted(str(r.uri) for r in resources.resources)
            print(f"[resources] {len(uris)}: " + ", ".join(uris[:6])
                  + (" ..." if len(uris) > 6 else ""))

            call = await session.call_tool("list_files", {"directory": "resumes"})
            payload = json.loads(call.content[0].text)
            if not payload.get("success"):
                print(f"[list_files] FAILED: {payload.get('error')}")
                return 1
            names = [f["name"] for f in payload["files"]]
            print(f"[list_files] resumes/ has {payload['count']} files: "
                  + ", ".join(names[:5]) + (" ..." if len(names) > 5 else ""))

            file_uris = [u for u in uris if u != "resume://index"]
            if file_uris:
                target = file_uris[0]
                content = await session.read_resource(AnyUrl(target))
                text = content.contents[0].text
                preview = " ".join(text.split())[:120]
                print(f"[resource]  {target} -> {len(text)} chars: {preview!r}")
            else:
                print("[resource]  no per-file resume resources registered")

            print("[smoke]     OK")
            return 0


def main() -> int:
    url = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_URL
    try:
        return asyncio.run(smoke(url))
    except Exception as exc:  # noqa: BLE001 - CLI boundary, report and exit
        print(f"[smoke]     FAILED: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
