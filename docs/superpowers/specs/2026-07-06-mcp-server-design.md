# Spec: File-System MCP Server & Agent MCP Client (Milestone 4)

- **Date:** 2026-07-06
- **Status:** Approved
- **Scope:** `filesystem_mcp_server.py` (new), `mcp_fs_client.py` (new), `matching_agent.py` (refactor), `agent_cli.py` (flags)

## 1. Objective

Decouple the M3 LangGraph matching agent from `fs_tools.py` by exposing the M1 file-system tools as an MCP server (JSON-RPC 2.0), adding `watch_directory` and `batch_process`, publishing resumes as MCP resources, and refactoring the agent to consume everything through an MCP client — with identical end-user behaviour.

## 2. Key Decisions

| # | Decision | Rationale |
|---|----------|-----------|
| D1 | Official MCP Python SDK (`mcp>=1.28,<2`), `mcp.server.fastmcp.FastMCP` | JSON-RPC 2.0 framing, schema generation, and protocol errors handled by the reference implementation — spec compliance by construction |
| D2 | Transport: Streamable HTTP at `/mcp`; custom `GET /health` route | Long-lived multi-client server matches the assignment framing; health probe for ops. stdio reserved for the bonus DDG server (per-session child process) |
| D3 | Config precedence CLI (`--base-dir/--host/--port`) > env (`FS_TOOLS_BASE_DIR`, `MCP_FS_HOST=127.0.0.1`, `MCP_FS_PORT=8765`) > defaults | Standard layered config; loopback default keeps the sandbox private |
| D4 | Two-tier error model: domain outcomes stay `{"success": false, "error"}` dicts; argument/programmer errors raise `ValueError` → FastMCP `isError` CallToolResult; protocol errors → SDK | Agent branches on domain outcomes as data; caller bugs fail loudly; JSON-RPC layer never hand-rolled |
| D5 | Tools wrap `fs_tools` (no reimplementation); `list_files` result wrapped as `{"success", "files"}` | Preserves M1 sandbox guarantees and gives every tool a uniform dict envelope |
| D6 | `watch_directory` = stateful poll cursor: first call → `watch_id` + snapshot as `new`; later calls diff mtime/size → `{"watch_id","new","modified","deleted","checked_at","success"}` | New-resume monitoring without server-push; cursors in-memory per process |
| D7 | `batch_process(operation=read\|metadata\|search, filepaths XOR directory+extension)` on `ThreadPoolExecutor(max_workers=4)`; per-file failures recorded, batch still succeeds → `{"success","processed","failed","results"}` | Efficient multi-file handling; one corrupt resume never aborts a run |
| D8 | Resources: `resume://{filename}` template (extracted text); startup scan of `resumes/` registers concrete resources for `resources/list`; `resume://index` → JSON corpus metadata | Discovery for generic MCP hosts, not just this agent |
| D9 | Client: `FileStore` Protocol (sync: `read_file`, `write_file`, `list_files`, `search_in_file`, `watch_directory`, `batch_process`); `LocalFileStore` (fs_tools, offline/test default); `McpFileStore(url, timeout=30)` | Agent depends on an interface, not a transport; tests run offline |
| D10 | `McpFileStore` concurrency: daemon thread runs a private asyncio loop; one coroutine opens `streamablehttp_client` + `ClientSession` and closes them in the same task (anyio cancel-scope safety); sync bridge via `run_coroutine_threadsafe` with timeout | LangGraph nodes are sync; anyio scopes must enter/exit on one task |
| D11 | Agent refactor: drop `import fs_tools`; `Engine` gains `fs: FileStore` (default `LocalFileStore`) and `web: McpWebSearch \| None`; `deep_analyze` → `engine.fs.read_file` + optional web context (try/except degrade); `write_decision_log(fs, ...)`; `MatchingAgent(fs=, web=)` | Same graph topology and behaviour; I/O surface swapped behind the protocol |
| D12 | `agent_cli.py`: `--mcp-url` (env `MCP_FS_URL`, default `http://127.0.0.1:8765/mcp`), `--local-fs`, `--require-mcp`, `--web-search`; unreachable server → warn + `LocalFileStore` fallback unless `--require-mcp` | Demo-friendly, robust default; strict mode when MCP must be proven |
| D13 | Refactor boundary: only agent runtime I/O via MCP; `job_matcher.py`/`resume_rag.py` keep local `fs_tools` | RAG indexing is an offline pipeline with process-local Chroma persistence; MCP standardizes the agent's runtime I/O surface (assignment intent) |
| D14 | Bonus: `McpWebSearch` spawns `duckduckgo-mcp-server` via stdio (keyless) | Multi-MCP integration with zero credential burden |

## 3. Interfaces (summary)

- Server tools: `read_file(filepath)`, `list_files(directory=".", extension=None)`, `write_file(filepath, content)`, `search_in_file(filepath, query)`, `watch_directory(directory, extension=None, watch_id=None)`, `batch_process(operation, filepaths=None, directory=None, extension=None, query=None)`.
- Resources: `resume://{filename}`, concrete per-file registrations, `resume://index`.
- Full parameter/return documentation: `docs/features.md`. Message flow and diagrams: `docs/architecture.md`, `docs/diagrams/agent_mcp_interaction.md`.

## 4. Testing Strategy

| Layer | Approach | Offline? |
|-------|----------|----------|
| Server units | Call the underlying `_impl` helpers directly (watch diffing, batch dispatch, config precedence, error tiers) against a tmp sandbox | Yes |
| Protocol | `mcp` in-memory client↔server session: `initialize`, `tools/list` (6 tools + schemas), `tools/call` happy/error paths, `resources/list`/`resources/read` | Yes |
| Client | `McpFileStore` against the in-memory session; `LocalFileStore` parity with `fs_tools`; timeout behaviour | Yes |
| Agent | Existing M3 graph tests run with `StubLLM` + `LocalFileStore`/`FakeFileStore` — proves the refactor preserved behaviour; `deep_analyze` web-context degradation with a failing fake `web` | Yes |
| Integration | Spawn `filesystem_mcp_server.py` as a real subprocess on a free port; `McpFileStore` end-to-end over HTTP: read/write/watch/batch + `/health` | Yes (localhost) |

Test scenarios and expected outcomes are enumerated in the test suite under `tests/`; no test requires network egress or an API key (StubLLM substitutes for Anthropic).

## 5. Risks & Mitigations

| Risk | Mitigation |
|------|------------|
| anyio cancel-scope corruption when bridging sync↔async | D10: session lifecycle confined to a single task on a dedicated loop thread |
| Server down during demo | `--require-mcp` for strict proof; default warn-and-fallback keeps the agent usable |
| Watch cursor loss on restart | Documented limitation; first call after restart re-snapshots (clients treat unknown `watch_id` as fresh) |
| Corrupt/unreadable resume in a batch | D7 partial-failure isolation |
| Web search flakiness (bonus) | try/except graceful degradation; feature opt-in via `--web-search` |
