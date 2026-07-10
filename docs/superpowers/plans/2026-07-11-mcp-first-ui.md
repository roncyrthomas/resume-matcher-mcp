# MCP-First Streamlit UI Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Rebuild the Streamlit UI so it opens on an MCP dashboard (server status, live tool discovery + playground, resources browser, JSON-RPC traffic log), demoting the M2 matcher to a third tab.

**Architecture:** Three additive discovery methods on `McpFileStore` expose `tools/list` / `resources/list` / `resources/read` through the existing `_SessionThread`. A new `RecordingFileStore` decorator (new module `mcp_traffic.py`) wraps any `FileStore` and appends immutable `TrafficEntry` records to a caller-owned bounded deque — the agent and the dashboard playground share one wrapped store, so one log captures all traffic. A new `ui_mcp.py` holds four thin panel-render functions; `app.py` is restructured (tabs, sidebar, captions) around them.

**Tech Stack:** Python 3.11+, Streamlit, `mcp` SDK (already in requirements), pytest with the existing live-subprocess-server fixture pattern.

**Spec:** `docs/superpowers/specs/2026-07-11-mcp-focused-ui-design.md`

## Global Constraints

- Do NOT modify `McpFileStore._call`, the 6 existing tool methods, `_SessionThread`, or the agent graph — discovery methods are strictly additive.
- All new discovery/wrapper failures return structured values (`[]` or `{"success": False, "error": ...}`) — the dashboard must never crash mid-demo.
- `TrafficEntry` is a frozen dataclass; entries are never mutated after append.
- Truncation limits: string arguments to 200 chars, result `content` to 2,000 chars.
- Traffic deque: `collections.deque(maxlen=200)`, owned by the caller (session state in the app, plain deque in tests).
- Type annotations on all new function signatures (PEP 8, project convention).
- Run commands from repo root `D:\Airtribe\resume-matcher-mcp` with `.venv\Scripts\python.exe`.
- Resource URIs pass through pydantic `AnyUrl` on the server, which may normalize (e.g. trailing slash). Compare URIs via `u.rstrip("/")`.

---

### Task 1: McpFileStore discovery methods

**Files:**
- Modify: `mcp_fs_client.py` (add 3 methods to `McpFileStore`, after `batch_process`, ~line 448)
- Test: `tests/test_mcp_fs_client.py` (append after the existing MCP-store tests)

**Interfaces:**
- Consumes: existing `self._session_thread.submit(coro, timeout)` and `self._session_thread.session` (a live `mcp.ClientSession`).
- Produces (used by Task 3's panels):
  - `list_tools() -> List[Dict[str, Any]]` — `[{"name": str, "description": str, "input_schema": dict}, ...]`, `[]` on any failure.
  - `list_resources() -> List[Dict[str, Any]]` — `[{"uri": str, "name": str, "description": str}, ...]`, `[]` on any failure.
  - `read_resource(uri: str) -> Dict[str, Any]` — `{"success": True, "uri", "content"}` or `{"success": False, "error"}`; never raises.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_mcp_fs_client.py` (uses the existing module-scoped `store` / `server_corpus` fixtures; corpus contains `resumes/alice.txt` and `resumes/bob.txt`):

```python
# --- discovery methods (M4 UI dashboard) --------------------------------------


def _norm(uri: str) -> str:
    """AnyUrl may normalize with a trailing slash; compare without it."""
    return uri.rstrip("/")


def test_mcp_list_tools_returns_six_with_schemas(store):
    tools = store.list_tools()
    names = {t["name"] for t in tools}
    assert names == {
        "read_file", "write_file", "list_files",
        "search_in_file", "watch_directory", "batch_process",
    }
    for tool in tools:
        assert isinstance(tool["description"], str)
        assert isinstance(tool["input_schema"], dict)
        assert tool["input_schema"].get("type") == "object"


def test_mcp_list_resources_includes_index_and_files(store):
    uris = {_norm(r["uri"]) for r in store.list_resources()}
    assert "resume://index" in uris
    assert "resume://alice.txt" in uris
    assert "resume://bob.txt" in uris


def test_mcp_read_resource_round_trips(store):
    result = store.read_resource("resume://alice.txt")
    assert result["success"] is True
    assert "Alice" in result["content"]


def test_mcp_read_resource_bad_uri_is_structured_error(store):
    result = store.read_resource("resume://does_not_exist.txt")
    assert result["success"] is False
    assert result["error"]
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv\Scripts\python.exe -m pytest tests/test_mcp_fs_client.py -q -k "list_tools or list_resources or read_resource"`
Expected: 4 FAILED with `AttributeError: 'McpFileStore' object has no attribute 'list_tools'` (etc.)

- [ ] **Step 3: Implement the three methods**

In `mcp_fs_client.py`, inside `McpFileStore`, directly after `batch_process` (before the `McpWebSearch` section):

```python
    # -- discovery (MCP dashboard) ---------------------------------------------

    def list_tools(self) -> List[Dict[str, Any]]:
        """Return the server's tools as ``[{name, description, input_schema}]``.

        Returns ``[]`` on any failure — the dashboard renders an empty
        explorer instead of crashing.
        """
        try:
            session = self._session_thread.session
            result = self._session_thread.submit(
                session.list_tools(), self._timeout
            )
            return [
                {
                    "name": tool.name,
                    "description": tool.description or "",
                    "input_schema": tool.inputSchema or {},
                }
                for tool in result.tools
            ]
        except Exception:  # noqa: BLE001 - structured degradation for the UI
            return []

    def list_resources(self) -> List[Dict[str, Any]]:
        """Return the server's resources as ``[{uri, name, description}]``.

        Returns ``[]`` on any failure.
        """
        try:
            session = self._session_thread.session
            result = self._session_thread.submit(
                session.list_resources(), self._timeout
            )
            return [
                {
                    "uri": str(res.uri),
                    "name": res.name or "",
                    "description": res.description or "",
                }
                for res in result.resources
            ]
        except Exception:  # noqa: BLE001 - structured degradation for the UI
            return []

    def read_resource(self, uri: str) -> Dict[str, Any]:
        """Read one resource by URI via ``resources/read``; never raises."""
        from pydantic import AnyUrl

        try:
            session = self._session_thread.session
            result = self._session_thread.submit(
                session.read_resource(AnyUrl(uri)), self._timeout
            )
            texts = [
                block.text
                for block in result.contents
                if getattr(block, "text", None) is not None
            ]
            if not texts:
                return {
                    "success": False,
                    "error": f"resource {uri} returned no text content",
                }
            return {"success": True, "uri": uri, "content": "\n".join(texts)}
        except Exception as exc:  # noqa: BLE001 - structured degradation
            return {"success": False, "error": f"could not read {uri}: {exc}"}
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv\Scripts\python.exe -m pytest tests/test_mcp_fs_client.py -q`
Expected: all pass (existing tests + 4 new). If `read_resource` on the bad URI hangs ~15 s before failing, that is the session timeout working — the test still passes.

- [ ] **Step 5: Commit**

```bash
git add mcp_fs_client.py tests/test_mcp_fs_client.py
git commit -m "feat: McpFileStore discovery methods (tools/resources list + read)"
```

---

### Task 2: mcp_traffic.py — TrafficEntry + RecordingFileStore

**Files:**
- Create: `mcp_traffic.py`
- Test: `tests/test_mcp_traffic.py` (new)

**Interfaces:**
- Consumes: the `FileStore` protocol from `mcp_fs_client` (6 methods, dict results with a `success` key).
- Produces (used by Tasks 3–4):
  - `TrafficEntry` — frozen dataclass, fields: `seq: int`, `tool: str`, `arguments: Dict[str, Any]`, `success: bool`, `duration_ms: float`, `result_summary: str`, `result: Dict[str, Any]`.
  - `RecordingFileStore(store, log)` — implements `FileStore`; `log` is a caller-owned `Deque[TrafficEntry]`; unknown attributes (`ping`, `close`, `list_tools`, `list_resources`, `read_resource`) pass through to the wrapped store via `__getattr__`; `.wrapped` property exposes the inner store.

- [ ] **Step 1: Write the failing tests**

Create `tests/test_mcp_traffic.py`:

```python
"""Offline tests for the RecordingFileStore traffic-log decorator."""

from __future__ import annotations

import sys
from collections import deque
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from mcp_fs_client import FileStore, LocalFileStore  # noqa: E402
from mcp_traffic import RecordingFileStore, TrafficEntry  # noqa: E402


@pytest.fixture()
def sandbox(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("FS_TOOLS_BASE_DIR", str(tmp_path))
    return tmp_path


def make_store(log):
    return RecordingFileStore(LocalFileStore(), log)


def test_satisfies_filestore_protocol(sandbox):
    assert isinstance(make_store(deque()), FileStore)


def test_read_file_is_recorded(sandbox):
    (sandbox / "a.txt").write_text("hello world", encoding="utf-8")
    log = deque(maxlen=200)
    store = make_store(log)
    result = store.read_file("a.txt")
    assert result["success"] is True
    assert len(log) == 1
    entry = log[0]
    assert entry.tool == "read_file"
    assert entry.arguments == {"filepath": "a.txt"}
    assert entry.success is True
    assert entry.seq == 1
    assert entry.duration_ms >= 0
    assert "chars" in entry.result_summary


def test_failure_recorded_not_raised(sandbox):
    log = deque(maxlen=200)
    store = make_store(log)
    result = store.read_file("missing.txt")
    assert result["success"] is False
    assert log[0].success is False
    assert log[0].result_summary  # the error text becomes the summary


def test_write_content_truncated_in_arguments(sandbox):
    log = deque(maxlen=200)
    store = make_store(log)
    store.write_file("out.txt", "x" * 500)
    recorded = log[0].arguments["content"]
    assert len(recorded) < 500
    assert recorded.startswith("x" * 200)


def test_seq_increments_and_maxlen_bounds(sandbox):
    (sandbox / "a.txt").write_text("hi", encoding="utf-8")
    log = deque(maxlen=3)
    store = make_store(log)
    for _ in range(5):
        store.read_file("a.txt")
    assert len(log) == 3
    assert [e.seq for e in log] == [3, 4, 5]


def test_all_six_methods_delegate_and_record(sandbox):
    (sandbox / "docs").mkdir()
    (sandbox / "docs" / "a.txt").write_text("python here", encoding="utf-8")
    log = deque(maxlen=200)
    store = make_store(log)
    store.read_file("docs/a.txt")
    store.write_file("docs/b.txt", "content")
    store.list_files("docs")
    store.search_in_file("docs/a.txt", "python")
    watch = store.watch_directory("docs")
    store.watch_directory("docs", watch_id=watch.get("watch_id"))
    store.batch_process(directory="docs", operation="metadata")
    tools = [e.tool for e in log]
    assert tools == [
        "read_file", "write_file", "list_files", "search_in_file",
        "watch_directory", "watch_directory", "batch_process",
    ]
    assert all(e.success for e in log)


def test_passthrough_of_non_filestore_attrs(sandbox):
    class PingableStore(LocalFileStore):
        def ping(self):
            return True

        def list_tools(self):
            return [{"name": "read_file"}]

    log = deque(maxlen=200)
    store = RecordingFileStore(PingableStore(), log)
    assert store.ping() is True
    assert store.list_tools() == [{"name": "read_file"}]
    assert len(log) == 0  # passthrough calls are not traffic
    assert isinstance(store.wrapped, PingableStore)


def test_entries_are_immutable(sandbox):
    (sandbox / "a.txt").write_text("hi", encoding="utf-8")
    log = deque(maxlen=200)
    make_store(log).read_file("a.txt")
    with pytest.raises(AttributeError):
        log[0].tool = "hacked"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv\Scripts\python.exe -m pytest tests/test_mcp_traffic.py -q`
Expected: collection error — `ModuleNotFoundError: No module named 'mcp_traffic'`

- [ ] **Step 3: Implement mcp_traffic.py**

Create `mcp_traffic.py`:

```python
"""Traffic recording for the MCP dashboard.

``RecordingFileStore`` decorates any :class:`mcp_fs_client.FileStore` and
appends one immutable :class:`TrafficEntry` per tool call to a caller-owned
deque (bounded by the caller, e.g. ``deque(maxlen=200)``). Both the agent's
calls and the dashboard playground's calls flow through the same wrapper, so
one log captures all MCP traffic.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Deque, Dict, List, Optional

_ARG_TRUNCATE = 200
_RESULT_TRUNCATE = 2000


@dataclass(frozen=True)
class TrafficEntry:
    """One recorded FileStore call. Immutable once appended."""

    seq: int
    tool: str
    arguments: Dict[str, Any]
    success: bool
    duration_ms: float
    result_summary: str
    result: Dict[str, Any]


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"… (+{len(text) - limit:,} chars)"


def _clean_arguments(arguments: Dict[str, Any]) -> Dict[str, Any]:
    """Drop Nones and truncate long strings for display."""
    cleaned: Dict[str, Any] = {}
    for key, value in arguments.items():
        if value is None:
            continue
        cleaned[key] = (
            _truncate(value, _ARG_TRUNCATE) if isinstance(value, str) else value
        )
    return cleaned


def _summarize(tool: str, result: Dict[str, Any]) -> str:
    """One human-readable line describing the call outcome."""
    if not result.get("success"):
        return _truncate(str(result.get("error", "failed")), 120)
    if tool == "read_file":
        return f"{len(str(result.get('content', ''))):,} chars read"
    if tool == "write_file":
        return f"{result.get('bytes_written', '?')} bytes written"
    if tool == "list_files":
        files = result.get("files")
        return f"{len(files)} files" if isinstance(files, list) else "listed"
    if tool == "search_in_file":
        return f"{result.get('match_count', 0)} matches"
    if tool == "watch_directory":
        parts = [
            f"{key}: {len(result[key])}"
            for key in ("new", "modified", "deleted")
            if isinstance(result.get(key), list)
        ]
        return ", ".join(parts) if parts else "watch polled"
    if tool == "batch_process":
        return (
            f"{result.get('processed', '?')} processed, "
            f"{result.get('failed', '?')} failed"
        )
    return "ok"


class RecordingFileStore:
    """FileStore decorator that logs every call as a :class:`TrafficEntry`.

    Args:
        store: The real store (``McpFileStore`` or ``LocalFileStore``).
        log: Caller-owned deque; the wrapper only ever appends to it.
    """

    def __init__(self, store: Any, log: Deque[TrafficEntry]) -> None:
        self._store = store
        self._log = log
        self._seq = 0

    @property
    def wrapped(self) -> Any:
        """The undecorated store (for status/discovery display)."""
        return self._store

    # -- recording core ----------------------------------------------------------

    def _call(self, tool: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        start = time.perf_counter()
        result: Dict[str, Any] = getattr(self._store, tool)(**arguments)
        duration_ms = (time.perf_counter() - start) * 1000.0

        self._seq += 1
        display_result = dict(result)
        content = display_result.get("content")
        if isinstance(content, str):
            display_result["content"] = _truncate(content, _RESULT_TRUNCATE)
        self._log.append(
            TrafficEntry(
                seq=self._seq,
                tool=tool,
                arguments=_clean_arguments(arguments),
                success=bool(result.get("success")),
                duration_ms=duration_ms,
                result_summary=_summarize(tool, result),
                result=display_result,
            )
        )
        return result

    # -- FileStore protocol --------------------------------------------------------

    def read_file(self, filepath: str) -> Dict[str, Any]:
        return self._call("read_file", {"filepath": filepath})

    def write_file(self, filepath: str, content: str) -> Dict[str, Any]:
        return self._call("write_file", {"filepath": filepath, "content": content})

    def list_files(
        self, directory: str, extension: Optional[str] = None
    ) -> Dict[str, Any]:
        return self._call(
            "list_files", {"directory": directory, "extension": extension}
        )

    def search_in_file(self, filepath: str, keyword: str) -> Dict[str, Any]:
        return self._call(
            "search_in_file", {"filepath": filepath, "keyword": keyword}
        )

    def watch_directory(
        self,
        directory: str = ".",
        extension: Optional[str] = None,
        watch_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        return self._call(
            "watch_directory",
            {"directory": directory, "extension": extension, "watch_id": watch_id},
        )

    def batch_process(
        self,
        filepaths: Optional[List[str]] = None,
        directory: Optional[str] = None,
        extension: Optional[str] = None,
        operation: str = "read",
        keyword: Optional[str] = None,
        max_workers: int = 4,
    ) -> Dict[str, Any]:
        return self._call(
            "batch_process",
            {
                "filepaths": filepaths,
                "directory": directory,
                "extension": extension,
                "operation": operation,
                "keyword": keyword,
                "max_workers": max_workers,
            },
        )

    # -- passthrough (ping/close/discovery, not recorded as traffic) ---------------

    def __getattr__(self, name: str) -> Any:
        return getattr(self._store, name)
```

Note: `watch_directory`/`list_files`/`batch_process` pass `None` values through to the wrapped store's own defaults — both store types accept `None` for those parameters, so no filtering is needed here.

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv\Scripts\python.exe -m pytest tests/test_mcp_traffic.py -q`
Expected: 8 passed

- [ ] **Step 5: Commit**

```bash
git add mcp_traffic.py tests/test_mcp_traffic.py
git commit -m "feat: RecordingFileStore traffic log for the MCP dashboard"
```

---

### Task 3: ui_mcp.py — dashboard panels

**Files:**
- Create: `ui_mcp.py`

**Interfaces:**
- Consumes: `RecordingFileStore` instances (Task 2) — including `.wrapped`, and passthrough `list_tools()` / `list_resources()` / `read_resource(uri)` when the wrapped store is MCP-backed; `TrafficEntry` fields.
- Produces (used by Task 4):
  - `render_status(label: str, is_fallback: bool, mcp_url: str, on_reconnect: Callable[[], None]) -> None`
  - `render_tool_explorer(store: Any) -> None` (store is the *wrapped/recording* store, so playground calls land in the log)
  - `render_resources(store: Any, is_fallback: bool) -> None`
  - `render_traffic_log(log: Deque[TrafficEntry]) -> None`

No automated tests (thin Streamlit glue; logic already tested in Tasks 1–2). Verified by import check here and live run in Task 4.

- [ ] **Step 1: Create ui_mcp.py**

```python
"""Streamlit panels for the MCP dashboard tab.

Render functions take their dependencies explicitly (store, log, callbacks).
The only session state touched here is widget-local UI state (the
playground's watch cursor and pending resource selection).
"""

from __future__ import annotations

import json
import urllib.request
from typing import Any, Callable, Deque

import streamlit as st

from mcp_traffic import TrafficEntry

_FALLBACK_TOOLS = [
    ("read_file", "Read a file (txt/pdf/docx extraction) inside the sandbox."),
    ("write_file", "Write text content to a file inside the sandbox."),
    ("list_files", "List directory contents with metadata."),
    ("search_in_file", "Keyword search inside one file."),
    ("watch_directory", "Stateful poll cursor for new/modified/deleted files."),
    ("batch_process", "Concurrent multi-file read/metadata/search."),
]


def health_url(mcp_url: str) -> str:
    """``http://host:port/mcp`` -> ``http://host:port/health``."""
    return mcp_url.rsplit("/mcp", 1)[0] + "/health"


def _fetch_health(mcp_url: str) -> dict:
    try:
        with urllib.request.urlopen(health_url(mcp_url), timeout=2) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception:  # noqa: BLE001 - the status panel must never crash
        return {}


# --- panel: server status ------------------------------------------------------------


def render_status(
    label: str,
    is_fallback: bool,
    mcp_url: str,
    on_reconnect: Callable[[], None],
) -> None:
    """Connection badge, endpoint info, health detail, reconnect button."""
    cols = st.columns([3, 2, 1])
    with cols[0]:
        if is_fallback:
            st.error("🔌 MCP server unreachable — running on local fallback tools")
            st.caption(
                "Start it with `python filesystem_mcp_server.py`, "
                "then click **Reconnect**."
            )
        else:
            st.success(f"🟢 Connected — {label}")
            st.caption(f"JSON-RPC 2.0 over Streamable HTTP · `{mcp_url}`")
    with cols[1]:
        if not is_fallback:
            health = _fetch_health(mcp_url)
            if health:
                st.metric("Health", health.get("status", "ok"))
                base_dir = health.get("base_dir")
                if base_dir:
                    st.caption(f"sandbox: `{base_dir}`")
            st.caption(f"[{health_url(mcp_url)}]({health_url(mcp_url)})")
    with cols[2]:
        if st.button("🔄 Reconnect", key="mcp_reconnect"):
            on_reconnect()
            st.rerun()


# --- panel: tool explorer + playground -------------------------------------------------


def _tool_form(store: Any, name: str) -> None:
    """Minimal invoke form for one tool; result rendered as raw JSON."""
    result: Any = None
    if name == "read_file":
        path = st.text_input("filepath", "resumes/", key="pg_read_path")
        if st.button("Call read_file", key="pg_read_go"):
            result = store.read_file(path)
    elif name == "write_file":
        path = st.text_input("filepath", "results/playground.txt", key="pg_write_path")
        content = st.text_area("content", "hello from the MCP dashboard",
                               key="pg_write_content")
        if st.button("Call write_file", key="pg_write_go"):
            result = store.write_file(path, content)
    elif name == "list_files":
        directory = st.text_input("directory", "resumes", key="pg_list_dir")
        if st.button("Call list_files", key="pg_list_go"):
            result = store.list_files(directory)
    elif name == "search_in_file":
        path = st.text_input("filepath", "resumes/", key="pg_search_path")
        keyword = st.text_input("keyword", "python", key="pg_search_kw")
        if st.button("Call search_in_file", key="pg_search_go"):
            result = store.search_in_file(path, keyword)
    elif name == "watch_directory":
        directory = st.text_input("directory", "resumes", key="pg_watch_dir")
        watch_id = st.session_state.get("pg_watch_id")
        st.caption(
            f"active cursor: `{watch_id}` — poll again to see changes"
            if watch_id else
            "first call baselines the directory and returns a watch_id"
        )
        cols = st.columns(2)
        if cols[0].button("Poll watch", key="pg_watch_go"):
            result = store.watch_directory(directory, watch_id=watch_id)
            if isinstance(result, dict) and result.get("watch_id"):
                st.session_state["pg_watch_id"] = result["watch_id"]
        if cols[1].button("Reset cursor", key="pg_watch_reset"):
            st.session_state.pop("pg_watch_id", None)
            st.rerun()
    elif name == "batch_process":
        directory = st.text_input("directory", "resumes", key="pg_batch_dir")
        operation = st.selectbox("operation", ("metadata", "read", "search"),
                                 key="pg_batch_op")
        keyword = st.text_input("keyword (search only)", "python",
                                key="pg_batch_kw")
        if st.button("Call batch_process", key="pg_batch_go"):
            result = store.batch_process(
                directory=directory, operation=operation,
                keyword=keyword if operation == "search" else None,
            )
    if result is not None:
        st.json(result)


def render_tool_explorer(store: Any) -> None:
    """Live ``tools/list`` with schemas + an invoke form per tool."""
    st.subheader("🧰 Tools")
    list_tools = getattr(store, "list_tools", None)
    tools = list_tools() if callable(list_tools) else []
    if tools:
        st.caption(f"`tools/list` → {len(tools)} tools discovered live from the server")
        for tool in tools:
            with st.expander(f"`{tool['name']}` — {tool['description'][:80]}"):
                st.markdown(tool["description"] or "*no description*")
                with st.popover("input JSON Schema"):
                    st.json(tool["input_schema"])
                _tool_form(store, tool["name"])
    else:
        st.caption("server offline — showing local tool equivalents")
        for name, description in _FALLBACK_TOOLS:
            with st.expander(f"`{name}` — {description}"):
                _tool_form(store, name)


# --- panel: resources browser -----------------------------------------------------------


def render_resources(store: Any, is_fallback: bool) -> None:
    """Live ``resources/list``; click a resume:// URI to read it."""
    st.subheader("🗂️ Resources")
    if is_fallback:
        st.info("Resources are an MCP concept — connect the server to browse "
                "`resume://` resources.")
        return
    resources = store.list_resources()
    if not resources:
        st.caption("no resources discovered")
        return
    st.caption(f"`resources/list` → {len(resources)} `resume://` resources")
    uris = [r["uri"] for r in resources]
    selected = st.selectbox("resource", uris, key="res_selected",
                            format_func=lambda u: u.rstrip("/"))
    if st.button("resources/read", key="res_read_go"):
        result = store.read_resource(selected)
        if result.get("success"):
            st.text_area("content", result.get("content", ""), height=220,
                         key="res_content", disabled=True)
        else:
            st.error(result.get("error", "read failed"))


# --- panel: traffic log ------------------------------------------------------------------


def render_traffic_log(log: Deque[TrafficEntry]) -> None:
    """Newest-first log of every FileStore call this session."""
    head = st.columns([3, 1, 1])
    head[0].subheader("📡 JSON-RPC traffic")
    head[1].metric("calls", len(log))
    if head[2].button("Clear", key="traffic_clear"):
        log.clear()
        st.rerun()
    if not log:
        st.caption(
            "No calls yet — invoke a tool above, or run a deep screen in "
            "**Agent Chat** and watch its `read_file` calls appear here."
        )
        return
    for entry in reversed(log):
        badge = "🟢" if entry.success else "🔴"
        header = (f"{badge} #{entry.seq} `tools/call {entry.tool}` · "
                  f"{entry.duration_ms:.0f} ms · {entry.result_summary}")
        with st.expander(header):
            st.json({"arguments": entry.arguments, "result": entry.result})
```

- [ ] **Step 2: Verify the module imports cleanly**

Run: `.venv\Scripts\python.exe -c "import ui_mcp; print('ok')"`
Expected: `ok`

- [ ] **Step 3: Commit**

```bash
git add ui_mcp.py
git commit -m "feat: MCP dashboard panels (status, tool playground, resources, traffic log)"
```

---

### Task 4: app.py restructure — MCP-first tabs and sidebar

**Files:**
- Modify: `app.py` (docstring ~1-11, `get_agent_file_store` ~121-152, page scaffold ~359-367, sidebar ~371-432, tabs ~436)

**Interfaces:**
- Consumes: `RecordingFileStore` (Task 2), `ui_mcp` render functions (Task 3).
- Produces: session-state contract — `st.session_state["mcp_traffic"]` is the shared `deque(maxlen=200)`; `st.session_state["agent_fs"]` now holds a `RecordingFileStore`.

- [ ] **Step 1: Update module docstring**

Replace lines 1-11 (the module docstring) with:

```python
"""Streamlit UI for the MCP-backed resume matcher (Milestone 4).

Run from the project root:

    streamlit run app.py

The app opens on the **MCP Dashboard** — live server status, tool discovery
and playground, resume:// resources, and a JSON-RPC traffic log fed by every
FileStore call (agent and playground alike). **Agent Chat** hosts the
LangGraph HITL agent whose file I/O flows through the MCP client facade;
the one-shot M2 **Matcher** remains as the baseline retrieval demo.
"""
```

- [ ] **Step 2: Wrap the store in RecordingFileStore inside get_agent_file_store**

Replace the body after the ping-check (the `if "agent_fs" not in st.session_state:` block, ~lines 140-152) with:

```python
    if "agent_fs" not in st.session_state:
        from collections import deque

        from mcp_fs_client import DEFAULT_MCP_URL, LocalFileStore, McpFileStore
        from mcp_traffic import RecordingFileStore

        traffic = st.session_state.setdefault("mcp_traffic", deque(maxlen=200))
        url = os.environ.get("MCP_FS_URL", DEFAULT_MCP_URL)
        try:
            st.session_state["agent_fs"] = RecordingFileStore(
                McpFileStore(url, timeout=3.0), traffic
            )
            st.session_state["agent_fs_label"] = f"MCP filesystem server · {url}"
            st.session_state["agent_fs_fallback"] = False
        except ConnectionError:
            st.session_state["agent_fs"] = RecordingFileStore(
                LocalFileStore(), traffic
            )
            st.session_state["agent_fs_label"] = "local filesystem tools"
            st.session_state["agent_fs_fallback"] = True
    return st.session_state["agent_fs"]
```

(The ping-check at the top of the function keeps working unchanged: `cached.ping()` and `close()` pass through `RecordingFileStore.__getattr__` to the wrapped store. `LocalFileStore` has no `ping`, but that path is already guarded by `agent_fs_fallback`.)

- [ ] **Step 3: Rewrite the page scaffold (title + caption)**

Replace the current `st.title`/`st.caption` block (~lines 361-367) with:

```python
st.set_page_config(page_title="Resume Matcher × MCP", page_icon="🔌", layout="wide")
st.title("🔌 Resume Matcher × MCP")
st.caption(
    "LangGraph HITL agent whose file I/O crosses a real protocol boundary: "
    "a FastMCP filesystem server speaking **JSON-RPC 2.0 over Streamable HTTP** "
    "(6 tools + `resume://` resources), plus an optional DuckDuckGo MCP "
    "sidecar over stdio."
)
```

- [ ] **Step 4: Restructure the sidebar — MCP first, matcher knobs in an expander**

Replace the whole `with st.sidebar:` block (~lines 371-432) with (contents unchanged except regrouping — Corpus/Matching/Index widgets keep their keys/defaults so the Matcher tab code is untouched):

```python
with st.sidebar:
    st.header("🔌 MCP connection")
    get_agent_file_store()
    if st.session_state.get("agent_fs_fallback"):
        st.error("server unreachable — local fallback")
        st.caption("start: `python filesystem_mcp_server.py`")
    else:
        st.success("connected")
        st.caption(st.session_state.get("agent_fs_label", ""))
    st.checkbox(
        "Use web search (DuckDuckGo MCP)", key="agent_web_enabled",
        help="Adds market/skill web context to deep screens (needs the "
             "duckduckgo-mcp-server package). Applies to new chats.",
    )

    st.divider()
    with st.expander("🎯 M2 Matcher settings"):
        st.subheader("Corpus")
        corpus_label = st.radio("Resume corpus", list(CORPORA), index=0)
        resumes_dir, collection = CORPORA[corpus_label]

        st.subheader("Matching")
        k = st.slider("Top-K candidates", min_value=1, max_value=20, value=10)
        mode = st.radio("Retrieval mode", MODES, index=1)
        semantic_weight = st.slider(
            "Semantic weight", min_value=0.0, max_value=1.0, value=0.65, step=0.05,
            help="Semantic share vs BM25 in hybrid modes; ignored in semantic-only.",
        )
        apply_filters = st.checkbox("Apply must-have filters", value=True)

        st.subheader("Index")
        use_llm = st.checkbox(
            "Use Claude for tricky resumes (auto)", value=False,
            help="During indexing, low-confidence resumes are re-extracted via the "
                 "Anthropic API (cached). Needs ANTHROPIC_API_KEY.",
        )
        if st.button("Rebuild index"):
            os.environ["RESUME_RAG_LLM"] = "auto" if use_llm else "off"
            rag = get_rag(resumes_dir, collection)
            with st.spinner(f"Re-indexing {resumes_dir}/ ..."):
                stats = rag.build_index(rebuild=True)
            st.success(
                f"{stats.files_indexed} files → {stats.chunks_indexed} chunks "
                f"(LLM-assisted: {stats.llm_assisted})"
            )
            st.rerun()

        st.subheader("Add a resume")
        resume_upload = st.file_uploader(
            "Drop a resume into the selected corpus", type=["txt", "pdf", "docx"],
            key="resume_upload",
        )
        if resume_upload is not None and st.button("Index it"):
            ok, info = save_upload(resume_upload, resumes_dir)
            if not ok:
                st.error(info)
            else:
                os.environ["RESUME_RAG_LLM"] = "auto" if use_llm else "off"
                rag = get_rag(resumes_dir, collection)
                before = rag.count()
                with st.spinner("Indexing new resume..."):
                    rag.build_index(rebuild=False)
                st.success(f"Indexed {Path(info).name} (+{rag.count() - before} chunks)")
                st.rerun()
```

- [ ] **Step 5: Reorder tabs and add the MCP Dashboard tab**

Replace the tab block (~line 436-439):

```python
tab_mcp, tab_agent, tab_match = st.tabs(
    ["🔌 MCP Dashboard", "🤖 Agent Chat", "🎯 Matcher (M2)"]
)

with tab_mcp:
    render_mcp_dashboard()

with tab_agent:
    render_agent_tab()
```

(The existing `with tab_match:` body stays exactly as-is.)

Add `render_mcp_dashboard` just above the page scaffold section (after `render_agent_tab`), plus the import — add `import ui_mcp` with the other top-of-file imports:

```python
def render_mcp_dashboard() -> None:
    """MCP status, tool playground, resources, and live traffic log."""
    import os as _os

    from mcp_fs_client import DEFAULT_MCP_URL

    store = get_agent_file_store()
    is_fallback = bool(st.session_state.get("agent_fs_fallback"))
    mcp_url = _os.environ.get("MCP_FS_URL", DEFAULT_MCP_URL)

    def reconnect() -> None:
        cached = st.session_state.pop("agent_fs", None)
        close = getattr(cached, "close", None)
        if close is not None:
            close()
        st.session_state.pop("agent_fs_fallback", None)
        st.session_state.pop("agent_fs_label", None)

    ui_mcp.render_status(
        st.session_state.get("agent_fs_label", ""), is_fallback, mcp_url, reconnect
    )
    st.divider()
    left, right = st.columns([3, 2])
    with left:
        ui_mcp.render_tool_explorer(store)
    with right:
        ui_mcp.render_resources(store, is_fallback)
    st.divider()
    ui_mcp.render_traffic_log(
        st.session_state.setdefault("mcp_traffic", deque(maxlen=200))
    )
```

This requires `from collections import deque` in `app.py`'s top-of-file imports (add it alongside `import os`).

- [ ] **Step 6: Full test suite + import smoke check**

Run: `.venv\Scripts\python.exe -m pytest -q`
Expected: all pass (174+: existing 170 + Task 1's 4; Task 2 added 8 more).

Run: `.venv\Scripts\python.exe -c "import ast; ast.parse(open('app.py', encoding='utf-8').read()); print('ok')"`
Expected: `ok`

- [ ] **Step 7: Live verification (manual, both modes)**

1. Terminal 1: `.venv\Scripts\python.exe filesystem_mcp_server.py`
2. Terminal 2: `.venv\Scripts\python.exe -m streamlit run app.py`
3. Verify: app opens on **MCP Dashboard**; status is green; tool explorer lists 6 tools with schemas; `read_file` playground call on a real resume path returns JSON AND appears in the traffic log; resources panel lists `resume://` URIs and reads one; Agent Chat deep-screen turns add `read_file` entries to the log.
4. Kill the server; click **Reconnect** → fallback badge + start hint; tool explorer still works via local tools; resources panel shows the info message.

- [ ] **Step 8: Commit**

```bash
git add app.py
git commit -m "feat: MCP-first UI — dashboard tab, MCP-led sidebar, matcher demoted to M2 tab"
```

---

### Task 5: README + push

**Files:**
- Modify: `README.md` (Run section)

**Interfaces:** none (docs only).

- [ ] **Step 1: Update the Run section's Streamlit line**

In `README.md`, replace:

```markdown
# Streamlit UI (connects to MCP automatically; web search is a sidebar toggle)
.venv\Scripts\python -m streamlit run app.py
```

with:

```markdown
# Streamlit UI — opens on the MCP Dashboard: live server status, tool
# playground, resume:// resources browser, and a JSON-RPC traffic log fed by
# every agent/playground call. Web search is a sidebar toggle.
.venv\Scripts\python -m streamlit run app.py
```

- [ ] **Step 2: Final suite + commit + push**

Run: `.venv\Scripts\python.exe -m pytest -q` — Expected: all pass.

```bash
git add README.md
git commit -m "docs: README notes the MCP dashboard UI"
git push
```
