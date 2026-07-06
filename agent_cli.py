"""agent_cli.py — streaming conversational CLI for the matching agent.

Usage (after `python resume_rag.py --rebuild`):

    python agent_cli.py job_descriptions/senior_ml_engineer.txt
    python agent_cli.py "Senior React engineer, 5+ years" -k 5 --anonymize

Then chat: refine ("weight experience higher"), compare ("compare the top 3"),
interview ("interview questions for <name>"), screen ("deep-screen the top 10"),
or done.
"""

from __future__ import annotations

import argparse
import os
import time
from typing import List, Optional, Tuple

import fs_tools
from agent_llm import AnthropicLLM
from job_matcher import JobMatcher
from matching_agent import (
    MatchingAgent,
    anonymize_jd_or_resume,
    write_decision_log,
)
from mcp_fs_client import (
    DEFAULT_MCP_URL,
    FileStore,
    LocalFileStore,
    McpFileStore,
    McpWebSearch,
)

MCP_CONNECT_TIMEOUT = 5.0
MCP_START_HINT = "start it with: python filesystem_mcp_server.py"


def render_state(state: dict) -> str:
    """Format the latest report plus a shortlist line and a 'what next?' prompt."""
    lines = [state.get("report", "(no report)")]
    if state.get("shortlist"):
        lines.append("")
        lines.append("Candidates: " + ", ".join(
            f"{r['name']} ({r['score']})" for r in state["shortlist"]))
    lines.append("\nWhat next? (refine / compare / interview <name> / screen / done)")
    return "\n".join(lines)


def _load_jd(source: str) -> str:
    """Read *source* as a file if it exists, else treat it as inline JD text."""
    res = fs_tools.read_file(source)
    return str(res["content"]) if res.get("success") else source


def build_file_store(mcp_url: str, local_fs: bool,
                     require_mcp: bool) -> Tuple[FileStore, str]:
    """Pick the file store per CLI flags: (store, description-line).

    Raises:
        SystemExit: If ``require_mcp`` is set and the MCP server is down.
    """
    if local_fs:
        return LocalFileStore(), "[fs] using local filesystem tools (--local-fs)"
    try:
        store = McpFileStore(mcp_url, timeout=MCP_CONNECT_TIMEOUT)
        return store, f"[fs] using MCP filesystem server at {mcp_url}"
    except ConnectionError as exc:
        if require_mcp:
            raise SystemExit(f"error: {exc}\nhint: {MCP_START_HINT}")
        print("[warn] MCP server unreachable — falling back to local "
              "filesystem tools")
        return LocalFileStore(), "[fs] using local filesystem tools (fallback)"


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Conversational resume-matching agent.")
    parser.add_argument("jd", help="path to a JD file or inline JD text")
    parser.add_argument("-k", type=int, default=10, help="number of matches (default 10)")
    parser.add_argument("--anonymize", action="store_true",
                        help="redact the name/contact preamble before matching")
    parser.add_argument("--mcp-url",
                        default=os.environ.get("MCP_FS_URL", DEFAULT_MCP_URL),
                        help="filesystem MCP server URL (env MCP_FS_URL)")
    parser.add_argument("--local-fs", action="store_true",
                        help="skip MCP and use in-process filesystem tools")
    parser.add_argument("--require-mcp", action="store_true",
                        help="fail instead of falling back when MCP is unreachable")
    parser.add_argument("--web-search", action="store_true",
                        help="enrich deep screens with DuckDuckGo MCP web search")
    args = parser.parse_args(argv)

    jd_text = _load_jd(args.jd)
    if args.anonymize:
        jd_text = anonymize_jd_or_resume(jd_text)

    store, store_line = build_file_store(args.mcp_url, args.local_fs,
                                         args.require_mcp)
    print(store_line)
    web = McpWebSearch() if args.web_search else None
    if web is not None:
        print("[web] DuckDuckGo MCP web search enabled")

    try:
        agent = MatchingAgent(JobMatcher(), AnthropicLLM(), fs=store, web=web)
        state = agent.start(jd_text, k=args.k)
        print(render_state(state))

        while "__interrupt__" in state:
            try:
                message = input("\n> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not message:
                continue
            state = agent.send(message)
            print(render_state(state))
            if state.get("last_intent") == "done":
                break

        # Auditable record of the final run, written through the same store
        # (i.e. via the MCP server when connected).
        if state.get("shortlist"):
            log_path = time.strftime("results/decision_log_%Y%m%d_%H%M%S.json")
            written = write_decision_log(state, log_path, fs=store)
            if written.get("success"):
                print(f"[log] decision log written to {written['filepath']}")
            else:
                print(f"[warn] decision log not written: {written.get('error')}")
        print("\nGoodbye.")
    finally:
        for closable in (store, web):
            close = getattr(closable, "close", None)
            if close is not None:
                close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
