"""demo_m4.py — narrated end-to-end demo of Milestone 4 (MCP + agent).

Launches the filesystem MCP server as a subprocess, connects the MCP client
facade, walks through every MCP capability (read / search / watch / batch),
then runs the LangGraph matching agent end-to-end with the MCP-backed file
store and writes an auditable decision log THROUGH the MCP server.

Usage (from the repo root):

    python scripts/demo_m4.py               # full demo (server + tools + agent)
    python scripts/demo_m4.py --skip-agent  # fast tools-only demo
    python scripts/demo_m4.py --keep-server # leave the server running afterwards

Exit code 0 on success, 1 on failure. ASCII-only output (safe on cp1252).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SERVER_SCRIPT = ROOT / "filesystem_mcp_server.py"
DROPPED_FILE = ROOT / "resumes" / "demo_dropped_resume.txt"
DECISION_LOG_PATH = "results/demo_decision_log.json"
HEALTH_TIMEOUT_S = 60.0
DEMO_JD = "senior python backend engineer"

DROPPED_CONTENT = """Demo Candidate
demo.candidate@example.com

SKILLS
Python, FastAPI, PostgreSQL, Docker

EXPERIENCE
Backend Engineer at DemoCorp (2019-2025). Built REST APIs in Python.
"""


class DemoError(RuntimeError):
    """Raised when a demo step does not produce the expected result."""


# --- output helpers -------------------------------------------------------------


def banner(title: str) -> None:
    line = "=" * 70
    print(f"\n{line}\n== {title}\n{line}")


def step(msg: str) -> None:
    print(f"\n  -> {msg}")


def show(label: str, value: object, limit: int = 300) -> None:
    text = value if isinstance(value, str) else json.dumps(value, default=str)
    if len(text) > limit:
        text = text[:limit] + " ..."
    print(f"     {label}: {text}")


def expect(condition: bool, what: str) -> None:
    if not condition:
        raise DemoError(f"expected {what}")


# --- step 1: server subprocess -----------------------------------------------------


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def launch_server(port: int, log_path: Path) -> subprocess.Popen:
    cmd = [
        sys.executable,
        str(SERVER_SCRIPT),
        "--base-dir", str(ROOT),
        "--host", "127.0.0.1",
        "--port", str(port),
    ]
    step(f"launching: {' '.join(cmd[1:])}")
    log_file = open(log_path, "w", encoding="utf-8")  # noqa: SIM115 - outlives call
    return subprocess.Popen(
        cmd, cwd=str(ROOT), stdout=log_file, stderr=subprocess.STDOUT
    )


def wait_for_health(port: int, proc: subprocess.Popen, log_path: Path) -> dict:
    url = f"http://127.0.0.1:{port}/health"
    step(f"polling {url} until ready ...")
    deadline = time.monotonic() + HEALTH_TIMEOUT_S
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-2000:]
            raise DemoError(f"server exited early (code {proc.returncode}):\n{tail}")
        try:
            with urllib.request.urlopen(url, timeout=2) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
                print(f"     health: {json.dumps(payload)}")
                return payload
        except OSError:
            time.sleep(0.25)
    raise DemoError(f"server not healthy within {HEALTH_TIMEOUT_S:.0f}s")


# --- step 2: MCP discovery ---------------------------------------------------------


async def _discover(url: str) -> dict:
    from mcp import ClientSession
    from mcp.client.streamable_http import streamablehttp_client

    async with streamablehttp_client(url) as (read_stream, write_stream, _sid):
        async with ClientSession(read_stream, write_stream) as session:
            init = await session.initialize()
            tools = await session.list_tools()
            resources = await session.list_resources()
            return {
                "server": init.serverInfo.name,
                "protocol": init.protocolVersion,
                "tools": sorted(t.name for t in tools.tools),
                "resources": sorted(str(r.uri) for r in resources.resources),
            }


def discover(url: str) -> None:
    info = asyncio.run(_discover(url))
    print(f"     server   : {info['server']} (protocol {info['protocol']})")
    print(f"     tools    : {len(info['tools'])} -> {', '.join(info['tools'])}")
    uris = info["resources"]
    preview = ", ".join(uris[:5]) + (" ..." if len(uris) > 5 else "")
    print(f"     resources: {len(uris)} -> {preview}")


# --- steps 3-5: MCP tool walkthrough ---------------------------------------------


def pick_text_resume(store) -> str:
    listing = store.list_files("resumes")
    expect(listing.get("success") is True, "list_files to succeed")
    names = [f["name"] for f in listing["files"] if str(f["name"]).endswith(".txt")]
    expect(bool(names), "at least one .txt resume in resumes/")
    chosen = f"resumes/{names[0]}"
    print(f"     resumes/ holds {listing['count']} files; using {chosen}")
    return chosen


def demo_read_and_search(store, resume_path: str) -> None:
    step(f"read_file({resume_path!r}) through MCP")
    result = store.read_file(resume_path)
    expect(result.get("success") is True, "read_file to succeed")
    preview = " ".join(str(result["content"]).split())[:160]
    show("content", preview)
    show("metadata", result.get("metadata", {}))

    step(f"search_in_file({resume_path!r}, keyword='python')")
    found = store.search_in_file(resume_path, "python")
    expect(found.get("success") is True, "search_in_file to succeed")
    print(f"     match_count: {found.get('match_count')}")
    for match in list(found.get("matches") or [])[:3]:
        show("match", match, limit=120)


def demo_watch(store) -> None:
    step("watch_directory('resumes') -- establish a watch cursor")
    first = store.watch_directory("resumes")
    expect(first.get("success") is True, "watch_directory to succeed")
    watch_id = first["watch_id"]
    print(f"     watch_id={watch_id}; baseline sees {len(first['new'])} files as new")

    step("drop resumes/demo_dropped_resume.txt via MCP write_file")
    written = store.write_file("resumes/demo_dropped_resume.txt", DROPPED_CONTENT)
    expect(written.get("success") is True, "write_file to succeed")
    time.sleep(0.5)

    poll = store.watch_directory("resumes", watch_id=watch_id)
    expect("demo_dropped_resume.txt" in poll.get("new", []),
           "watch poll to report the dropped file as NEW")
    print(f"     poll #1 -> new={poll['new']} modified={poll['modified']} "
          f"deleted={poll['deleted']}")

    step("delete the dropped file, poll the same cursor again")
    DROPPED_FILE.unlink()
    time.sleep(0.5)
    poll2 = store.watch_directory("resumes", watch_id=watch_id)
    expect("demo_dropped_resume.txt" in poll2.get("deleted", []),
           "watch poll to report the dropped file as DELETED")
    print(f"     poll #2 -> new={poll2['new']} modified={poll2['modified']} "
          f"deleted={poll2['deleted']}")


def demo_batch(store) -> None:
    step("batch_process(directory='resumes', operation='metadata')")
    batch = store.batch_process(directory="resumes", operation="metadata")
    expect(batch.get("success") is True, "batch_process to succeed")
    print(f"     processed={batch['processed']} failed={batch['failed']}")
    results = batch.get("results") or {}
    samples = (list(results.items()) if isinstance(results, dict)
               else list(enumerate(results)))
    for key, entry in samples[:3]:
        show(Path(str(key)).name, entry, limit=200)


# --- step 6: agent integration ----------------------------------------------------


class _FallbackMatcher:
    """Canned matcher used ONLY if the real RAG index cannot be built."""

    def match(self, jd_text: str, k: int = 10, **kwargs: object) -> dict:
        canned = [
            ("Demo Alice", "resumes/aisha_bello.txt", 88),
            ("Demo Bob", "resumes/alex_lee.txt", 74),
        ]
        return {"top_matches": [
            {
                "candidate_name": name,
                "resume_path": path,
                "match_score": score,
                "score_breakdown": {"skills": score, "experience": score},
                "matched_skills": ["Python"],
                "relevant_excerpts": ["Python backend experience."],
                "reasoning": "canned fallback ranking",
            }
            for name, path, score in canned[:k]
        ]}


def _stub_handler(system: str, prompt: str) -> str:
    low = prompt.lower()
    if "allowed labels" in low:
        return "done"
    if "recommendation" in low:
        return "Recommendation: hire. Strong Python backend depth."
    return ("Strengths: solid Python and backend engineering signal. "
            "Gap: confirm production cloud experience at interview.")


def build_matcher() -> tuple[object, str]:
    """Return (matcher, mode). Prefers the real RAG-backed JobMatcher."""
    from job_matcher import JobMatcher
    from resume_rag import ResumeRAG

    try:
        rag = ResumeRAG()
        if rag.count() == 0:
            step("building ResumeRAG index over resumes/ (one-time; "
                 "persisted to .chroma/) ...")
            started = time.monotonic()
            rag.build_index()
            print(f"     index built in {time.monotonic() - started:.1f}s "
                  f"({rag.count()} chunks)")
        else:
            print(f"     reusing existing .chroma index ({rag.count()} chunks)")
        return JobMatcher(rag=rag), "real JobMatcher + ResumeRAG (.chroma index)"
    except Exception as exc:  # noqa: BLE001 - demo must degrade, not die
        print(f"     WARNING: real matcher unavailable ({exc!r})")
        return _FallbackMatcher(), "FALLBACK fake matcher (canned candidates)"


def demo_agent(store) -> None:
    from agent_llm import StubLLM
    from matching_agent import MatchingAgent, write_decision_log

    matcher, mode = build_matcher()
    print(f"     AGENT MODE: {mode}")

    step(f"MatchingAgent.start({DEMO_JD!r}, k=3) with fs=McpFileStore")
    agent = MatchingAgent(matcher, StubLLM(_stub_handler),
                          thread_id="demo-m4", fs=store)
    state = agent.start(DEMO_JD, k=3)
    expect(bool(state.get("shortlist")), "agent to produce a shortlist")

    print("\n     --- agent report " + "-" * 44)
    for line in str(state.get("report", "")).splitlines():
        print(f"     {line}")
    print("     " + "-" * 61)

    step(f"write_decision_log -> {DECISION_LOG_PATH} (via MCP write_file)")
    written = write_decision_log(state, DECISION_LOG_PATH, fs=store)
    expect(written.get("success") is True, "decision log write to succeed")
    server_path = Path(str(written.get("filepath")))
    print(f"     server-side path: {server_path}")

    # read_file only extracts resume formats (.txt/.pdf/.docx), so show the
    # JSON the server wrote by reading its on-disk path directly.
    expect(server_path.is_file(), "decision log to exist at the server-side path")
    snippet = " ".join(server_path.read_text(encoding="utf-8").split())
    show("log snippet", snippet, limit=400)


# --- orchestration ------------------------------------------------------------------


def run_demo(args: argparse.Namespace) -> int:
    os.chdir(ROOT)
    os.environ["FS_TOOLS_BASE_DIR"] = str(ROOT)

    port = args.port or free_port()
    url = f"http://127.0.0.1:{port}/mcp"
    log_path = ROOT / "results" / "demo_m4_server.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    proc = None
    store = None
    try:
        banner("STEP 1/6: launch filesystem MCP server (subprocess)")
        proc = launch_server(port, log_path)
        wait_for_health(port, proc, log_path)

        banner("STEP 2/6: MCP discovery (initialize, tools/list, resources/list)")
        discover(url)

        banner("STEP 3/6: connect McpFileStore + read_file / search_in_file")
        from mcp_fs_client import McpFileStore

        store = McpFileStore(url)
        print(f"     connected to {url}; ping ok: {store.ping()}")
        resume_path = pick_text_resume(store)
        demo_read_and_search(store, resume_path)

        banner("STEP 4/6: watch_directory (new -> deleted lifecycle)")
        demo_watch(store)

        banner("STEP 5/6: batch_process metadata over resumes/")
        demo_batch(store)

        if args.skip_agent:
            banner("STEP 6/6: agent integration -- SKIPPED (--skip-agent)")
        else:
            banner("STEP 6/6: MatchingAgent over the MCP file store")
            demo_agent(store)

        banner("DEMO COMPLETE: all steps passed")
        if args.keep_server:
            print(f"  server left running at {url} (--keep-server); "
                  f"pid={proc.pid}")
        return 0
    except DemoError as exc:
        print(f"\nDEMO FAILED: {exc}")
        return 1
    finally:
        if DROPPED_FILE.exists():
            DROPPED_FILE.unlink()
        if store is not None:
            store.close()
        if proc is not None and not args.keep_server:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
            print("  [teardown] MCP server terminated")


def main() -> int:
    parser = argparse.ArgumentParser(description="Milestone 4 end-to-end demo")
    parser.add_argument("--port", type=int, default=None,
                        help="server port (default: pick a free port)")
    parser.add_argument("--skip-agent", action="store_true",
                        help="run the MCP tools demo only (fast)")
    parser.add_argument("--keep-server", action="store_true",
                        help="leave the MCP server running after the demo")
    args = parser.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    return run_demo(args)


if __name__ == "__main__":
    raise SystemExit(main())
