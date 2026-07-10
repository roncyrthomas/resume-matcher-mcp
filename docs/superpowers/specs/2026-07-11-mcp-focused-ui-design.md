# Design — MCP-First Streamlit UI Rebuild

**Date:** 2026-07-11
**Status:** Approved (Approach A)
**Context:** M4 submission demo. The current `app.py` leads with the M2 RAG
story; MCP (the actual M4 deliverable) is a two-line sidebar caption. Rebuild
the UI so MCP is the star while keeping all existing functionality.

## Goals

1. App opens on an **MCP Dashboard**: server status, live tool discovery with
   an invocation playground, resources browser, and a live JSON-RPC traffic log.
2. Agent Chat becomes the second tab; the one-shot M2 Matcher is demoted to a
   third tab with its sidebar knobs collapsed into an expander.
3. Demo-reliability first: graceful behavior when the server is down
   (fallback badge, reconnect button), no crashes during a live demo.
4. Tests for all new non-UI logic (facade methods, recording wrapper).

## Non-goals

- No changes to the agent graph, matcher, RAG, or server.
- No auth/TLS, no persistence of the traffic log across sessions.
- No automated Streamlit UI tests (panels stay thin; logic lives in testable
  modules).

## Architecture (Approach A)

Three units, each independently testable:

### 1. `McpFileStore` discovery methods (additive, `mcp_fs_client.py`)

The `_SessionThread` already holds a live `ClientSession`; add thin sync
wrappers that submit to it:

| Method | MCP call | Returns |
|--------|----------|---------|
| `list_tools()` | `tools/list` | `[{"name", "description", "input_schema"}, ...]` |
| `list_resources()` | `resources/list` | `[{"uri", "name", "description"}, ...]` |
| `read_resource(uri)` | `resources/read` | `{"success": bool, "content" or "error"}` |

Failures return structured `{"success": False, "error": ...}` (or `[]` for the
list calls) rather than raising — the dashboard renders errors, it never
crashes. Existing `_call` and the 6 tool methods are untouched.

### 2. `RecordingFileStore` wrapper (new module `mcp_traffic.py`)

A decorator implementing the `FileStore` protocol. Wraps any store (MCP or
local) and records every call into a caller-supplied, bounded `deque`:

```python
@dataclass(frozen=True)
class TrafficEntry:
    seq: int            # monotonic per-log sequence (no wall-clock in tests)
    tool: str           # e.g. "read_file"
    arguments: dict     # as passed (content truncated to 200 chars for write_file)
    success: bool       # parsed from the result dict
    duration_ms: float
    result_summary: str # short human line, e.g. "1,432 chars read"
    result: dict        # full result (content truncated to 2,000 chars)
```

- Log is a `collections.deque(maxlen=200)` owned by the caller (session
  state in the app; a plain deque in tests). The wrapper never mutates entries
  after append (immutability rule).
- Delegates `ping`/`close`/discovery methods to the wrapped store when present
  (`getattr` passthrough) so it is drop-in for both store types.
- Both the agent's calls **and** playground invocations go through the same
  wrapped store → one unified log.

### 3. Dashboard panels (new module `ui_mcp.py`) + `app.py` restructure

`ui_mcp.py` exposes four render functions, each taking the store + log
explicitly (no hidden globals):

- `render_status(store, label, is_fallback)` — connected/fallback badge, server
  URL, `/health` link, base dir, **Reconnect** button (drops the cached store,
  reruns).
- `render_tool_explorer(store, log)` — live `tools/list`; one expander per tool
  showing description + input JSON Schema and a minimal invoke form:
  - `read_file` / `search_in_file` / `list_files`: text inputs.
  - `write_file`: path + textarea (sandbox: suggest `results/` prefix).
  - `watch_directory`: directory input; keeps `watch_id` in session state so
    repeated clicks demonstrate the new/modified/deleted cursor live.
  - `batch_process`: directory + operation selectbox.
  - Results render as `st.json` (raw, honest payloads).
  - In fallback mode (no MCP): explorer shows the 6 known tools from the
    `FileStore` protocol with a "server offline — showing local equivalents"
    caption; invocations still work through `LocalFileStore`.
- `render_resources(store)` — live `resources/list`; click a `resume://` URI to
  `resources/read` and show extracted text. Hidden (info message) in fallback
  mode — resources are an MCP-only concept.
- `render_traffic_log(log)` — newest-first table (seq, tool, success badge,
  duration, summary) with per-row expander showing full request/response JSON;
  "Clear log" button; call-count metric.

`app.py` changes:

- Title/caption rewritten to the M4 story: agent × MCP server, JSON-RPC 2.0
  over Streamable HTTP; the RAG pipeline caption moves to the Matcher tab.
- Tabs: `🔌 MCP Dashboard` (first/default) · `🤖 Agent Chat` · `🎯 Matcher (M2)`.
- `get_agent_file_store()` wraps whichever store it builds in
  `RecordingFileStore` with a session-state deque — the agent's deep-screen
  reads and decision-log writes appear in the dashboard traffic log
  automatically.
- Sidebar: **MCP connection** section on top (status line, URL, web-search
  toggle); existing Corpus/Matching/Index controls move into a collapsed
  `st.expander("M2 Matcher settings")`.
- Existing Matcher/Agent behavior otherwise unchanged.

## Data flow

```
Agent Chat turn ──▶ MatchingAgent ──▶ Engine.fs (RecordingFileStore)
                                          │ append TrafficEntry
Playground click ─▶ ui_mcp form ─────────▶┤
                                          ▼
                     st.session_state["mcp_traffic"] (deque maxlen=200)
                                          │
                     Dashboard traffic log renders newest-first
```

## Error handling

- Store construction failure → existing fallback path; dashboard shows the
  fallback badge + how-to-start hint (`python filesystem_mcp_server.py`).
- Discovery/tool call failure mid-session → structured error dict rendered in
  place; `ping()` recheck on next rerun rebuilds the store (existing logic).
- Traffic log records failures too (`success: False`) — failure is demo
  content, not a crash.

## Testing (submission-demo depth)

New tests in `tests/test_mcp_fs_client.py` (live-server pattern already there):

- `list_tools()` returns the 6 tools with schemas.
- `list_resources()` includes `resume://index`; tracks a dropped file.
- `read_resource()` round-trips a resume; bad URI → structured error.

New `tests/test_mcp_traffic.py` (offline, `LocalFileStore` + fakes):

- Wrapper delegates all 6 methods and records entries (tool, success,
  truncation, seq order).
- `maxlen` bound respected; failure results recorded with `success=False`.
- `ping`/`close`/discovery passthrough via `getattr`.

UI render functions are not auto-tested (thin Streamlit glue); verified by
running the app against a live server (`/verify` flow).

## File inventory

| File | Change |
|------|--------|
| `mcp_fs_client.py` | +3 additive methods on `McpFileStore` |
| `mcp_traffic.py` | new — `TrafficEntry`, `RecordingFileStore` |
| `ui_mcp.py` | new — 4 dashboard render functions |
| `app.py` | restructure: tabs, sidebar, caption, store wrapping |
| `tests/test_mcp_fs_client.py` | +discovery tests |
| `tests/test_mcp_traffic.py` | new |
| `README.md` | Run section: mention the dashboard |
