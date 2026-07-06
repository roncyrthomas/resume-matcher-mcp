# Test Scenarios — MCP Resource Usage and Agent Workflow (Milestone 4)

This document maps the assignment deliverable "test scenarios demonstrating MCP
resource usage and agent workflow" to the automated suite, the narrated demo
script, and the manual CLI scenario. Every claim below is backed by a named
test or a demo step you can run yourself.

## 1. How to run

### Automated suite (unit + integration)

```powershell
cd D:\Airtribe\resume-matcher-mcp
.\.venv\Scripts\python.exe -m pytest -q
```

Expected: **166 passed** (integration tests in `tests/test_mcp_fs_client.py`
start a real `filesystem_mcp_server.py` subprocess on a free port and talk to
it over streamable HTTP — no mocked transport).

### Narrated end-to-end demo (used for the assignment video)

```powershell
# Full demo: server subprocess + all 6 MCP tools + agent + decision log.
# First run builds the .chroma RAG index once (subsequent runs reuse it).
.\.venv\Scripts\python.exe scripts\demo_m4.py

# Fast tools-only demo (skips the agent / RAG index):
.\.venv\Scripts\python.exe scripts\demo_m4.py --skip-agent

# Leave the server running afterwards (e.g. to point agent_cli at it):
.\.venv\Scripts\python.exe scripts\demo_m4.py --keep-server
```

The demo exits 0 only if every step's expectation holds (it asserts, it does
not just print).

### Manual CLI scenario (two terminals)

```powershell
# Terminal 1 — start the MCP server on the default port 8765:
.\.venv\Scripts\python.exe filesystem_mcp_server.py --base-dir .

# Terminal 2 — run the agent CLI, hard-requiring the MCP backend:
.\.venv\Scripts\python.exe agent_cli.py --require-mcp
```

Then stop the server (Ctrl+C in terminal 1) and rerun terminal 2:

- `agent_cli.py --require-mcp` must exit with an error and a start hint.
- `agent_cli.py` (without the flag) must print
  `[fs] using local filesystem tools (fallback)` and continue working.

## 2. Scenario table

| ID | Purpose | Steps | Expected result | Automated by |
|----|---------|-------|-----------------|--------------|
| S1 | JSON-RPC discovery: `tools/list` and `resources/list` | Initialize an MCP session against the running server; list tools and resources | 6 tools (`read_file`, `write_file`, `list_files`, `search_in_file`, `watch_directory`, `batch_process`); one `resume://` resource per file in `resumes/` plus `resume://index` | `tests/test_filesystem_mcp_server.py::test_protocol_list_tools`, `::test_protocol_list_resources`; demo step 2 |
| S2 | Read a resume through MCP | `McpFileStore.read_file("resumes/<name>.txt")` against a live server | `{"success": True, content, metadata}` and content matches the bytes on disk | `tests/test_mcp_fs_client.py::test_mcp_read_file_round_trip`; demo step 3 |
| S3 | Write through MCP lands on the server's disk | `McpFileStore.write_file(...)`, then check the file under the server's `--base-dir` | `success: True`, `bytes_written` correct, file exists server-side | `tests/test_mcp_fs_client.py::test_mcp_write_file_creates_on_disk`; demo steps 4 and 6 |
| S4 | Keyword search inside a file via MCP | `McpFileStore.search_in_file(path, "python")` | `success: True`, `match_count` >= 1, matches carry char offsets + snippet | `tests/test_mcp_fs_client.py::test_mcp_search_in_file`; demo step 3 |
| S5 | `watch_directory` cursor detects new / modified / deleted files | Create a watch, then add, modify, and delete files between polls of the same `watch_id` | First call baselines (all files `new`); later polls report exactly the changed names under `new` / `modified` / `deleted` | `tests/test_filesystem_mcp_server.py::test_watch_detects_new_file`, `::test_watch_detects_modified_file`, `::test_watch_detects_deleted_file`, `::test_watch_snapshot_updates_between_polls`; live over HTTP: `tests/test_mcp_fs_client.py::test_mcp_watch_directory_detects_dropped_file`; demo step 4 (drop -> detect -> delete -> detect) |
| S6 | `batch_process` succeeds despite per-file failures | Batch a file list that includes a nonexistent path | Batch returns `success: True` with `processed`/`failed` counts; the bad file is reported inside `results`, not raised | `tests/test_filesystem_mcp_server.py::test_batch_partial_failure_still_succeeds`, `::test_batch_metadata_operation_omits_content`; happy path live: `tests/test_mcp_fs_client.py::test_mcp_batch_process_metadata`; demo step 5 |
| S7 | Domain errors are structured dicts, not protocol `isError` | Call `read_file` on a missing path through the MCP protocol | Result is NOT a protocol error; payload is `{"success": False, "error": ...}` so agents can branch on it | `tests/test_filesystem_mcp_server.py::test_protocol_call_tool_domain_error_is_structured`; `tests/test_mcp_fs_client.py::test_mcp_domain_error_is_structured`, `::test_parse_is_error_returns_error_dict` |
| S8 | Agent deep-screen reads resume bodies through the injected FileStore (MCP facade) | Run the `deep_analyze` node with an `Engine(fs=<FileStore>)` | The node fetches the resume via `fs.read_file(...)` (never direct disk I/O) and the LLM prompt contains the fetched body | `tests/test_matching_agent.py::test_deep_analyze_reads_resume_through_engine_fs`; live MCP-backed agent run: demo step 6 (`MatchingAgent(..., fs=McpFileStore)`) |
| S9 | Decision log persisted through the MCP store | After a run, call `write_decision_log(state, path, fs=store)` | JSON with `title`, `weights`, `candidates` written via the store's `write_file`; round-trips from disk | `tests/test_matching_agent.py::test_write_decision_log_uses_injected_store`, `::test_write_decision_log_roundtrips`; demo step 6 writes `results/demo_decision_log.json` through the live server and reads it back |
| S10 | Graceful fallback to `LocalFileStore` when the server is down | Run `agent_cli.py` with no server listening | CLI prints `[fs] using local filesystem tools (fallback)` and completes; connecting a store to a dead port raises `ConnectionError` with an actionable hint | Client-side guarantee: `tests/test_mcp_fs_client.py::test_mcp_close_is_idempotent_and_dead_port_raises`; CLI behavior: manual scenario above (no automated CLI test) |
| S11 | `--require-mcp` hard-fails when the server is down | Run `agent_cli.py --require-mcp` with no server listening | Process exits non-zero (`SystemExit`) with an error plus a hint on how to start the server | Manual scenario above (no automated CLI test; failure path exercised via S10's dead-port test) |
| S12 | Bonus: DuckDuckGo web-search MCP degrades gracefully | Construct `McpWebSearch` with a bogus command / kill the network; run a deep screen with a failing web sidecar | Construction never raises; `search()` returns `""`; `deep_analyze` still completes and omits the "Web context" block | `tests/test_mcp_fs_client.py::test_websearch_construct_with_bogus_command_is_safe`, `::test_websearch_close_before_any_search_is_safe`; `tests/test_matching_agent.py::test_deep_analyze_survives_web_search_failure` |

## 3. Notes on scope and honesty

- S8's automated test uses a `FakeFileStore` (protocol-conforming test double)
  to prove the node goes through the injected store; the demo's step 6 is what
  exercises the same path against a **real** `McpFileStore` over HTTP.
- S10/S11 CLI behaviors have no automated test today; they are covered by the
  manual two-terminal scenario and by the client-level dead-port test.
- The demo's agent step uses `StubLLM` (deterministic, offline) so the video
  requires no API key; ranking/shortlisting is fully deterministic and comes
  from the real `JobMatcher` + ChromaDB RAG index, not the LLM.
- `resources/list` also tracks the live directory: adding/removing resume
  files changes the resource set (`tests/test_filesystem_mcp_server.py::`
  `test_protocol_list_resources_tracks_live_directory`,
  `::test_protocol_resource_template_covers_new_files`).
