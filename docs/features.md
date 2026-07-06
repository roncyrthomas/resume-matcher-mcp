# Features — MCP Server, Client, and Agent Integration

All tools are served by `filesystem_mcp_server.py` (FastMCP, Streamable HTTP at `/mcp`). Paths are relative to the sandbox root (`FS_TOOLS_BASE_DIR`); any path escaping the sandbox returns a structured error. Domain failures return `{"success": false, "error": "..."}`; invalid arguments raise and surface as MCP `isError` results.

## 1. MCP Tools

### 1.1 read_file

| | |
|---|---|
| Signature | `read_file(filepath: str) -> dict` |
| Params | `filepath` — relative path; `.txt`, `.pdf`, `.docx` supported |
| Returns | `{"success": true, "filepath": ..., "content": <extracted text>}` |
| Errors | Missing file, unsupported extension, sandbox escape → `success: false` |

```json
{"name": "read_file", "arguments": {"filepath": "resumes/jane_doe.pdf"}}
```

### 1.2 list_files

| | |
|---|---|
| Signature | `list_files(directory: str = ".", extension: str | None = None) -> dict` |
| Params | `directory` — relative dir; `extension` — optional filter (e.g. `".pdf"`) |
| Returns | `{"success": true, "files": [...]}` — the M1 list is wrapped in an envelope so every tool returns a dict |
| Errors | Missing directory, sandbox escape → `success: false` |

### 1.3 write_file

| | |
|---|---|
| Signature | `write_file(filepath: str, content: str) -> dict` |
| Params | `filepath` — relative target; `content` — text to write |
| Returns | `{"success": true, "filepath": ..., "bytes_written": ...}` |
| Notes | Used by the agent's decision log (`decision_log.md`); parent dirs inside the sandbox are created as needed |

### 1.4 search_in_file

| | |
|---|---|
| Signature | `search_in_file(filepath: str, query: str) -> dict` |
| Params | `filepath` — file to search; `query` — case-insensitive term |
| Returns | `{"success": true, "matches": [{"line"/"context" ...}], ...}` |
| Errors | Empty query → `ValueError` (isError); missing file → `success: false` |

### 1.5 watch_directory (new in M4)

Stateful poll-cursor monitoring — designed for "notify me when new resumes arrive" without server-push infrastructure.

| | |
|---|---|
| Signature | `watch_directory(directory: str, extension: str | None = None, watch_id: str | None = None) -> dict` |
| Params | `directory` — dir to watch; `extension` — optional filter; `watch_id` — omit on first call, pass back on subsequent calls |
| Returns | `{"watch_id", "new", "modified", "deleted", "checked_at", "success"}` |

Semantics:

1. **First call** (`watch_id` omitted): server snapshots the directory (per-file mtime + size), stores it under a fresh `watch_id`, and returns the full snapshot as `"new"` — so a fresh watcher immediately sees the existing corpus.
2. **Subsequent calls** (same `watch_id`): server diffs the current directory against the stored snapshot — files absent from the snapshot → `new`; changed mtime/size → `modified`; missing from disk → `deleted` — then updates the cursor.
3. Cursors are in-memory per server process; an unknown `watch_id` starts a fresh snapshot.

```json
// poll 2 after dropping bob.pdf into resumes/
{"watch_id": "w-3f9c", "new": ["resumes/bob.pdf"], "modified": [], "deleted": [],
 "checked_at": "2026-07-06T10:14:02Z", "success": true}
```

### 1.6 batch_process (new in M4)

Concurrent multi-file operations with partial-failure isolation.

| | |
|---|---|
| Signature | `batch_process(operation: str, filepaths: list[str] | None = None, directory: str | None = None, extension: str | None = None, query: str | None = None) -> dict` |
| Inputs | Either an explicit `filepaths` list **or** `directory` (+ optional `extension`) — providing both or neither raises `ValueError` |
| `operation` | `read` (extract text) \| `metadata` (size, mtime, extension) \| `search` (requires `query`) |
| Concurrency | `ThreadPoolExecutor(max_workers=4)` |
| Returns | `{"success": true, "processed": N, "failed": M, "results": {filepath: per-file result}}` |

Per-file failures (corrupt PDF, missing file) appear in `results` with `success: false` and increment `failed`; the batch itself still succeeds — one bad resume never aborts a screening run.

```json
{"name": "batch_process",
 "arguments": {"operation": "search", "directory": "resumes", "extension": ".pdf", "query": "kubernetes"}}
```

## 2. MCP Resources

| URI | Kind | Content |
|-----|------|---------|
| `resume://{filename}` | Template | Extracted text of one resume (same extraction path as `read_file`) |
| `resume://<each file>` | Concrete | At startup the server scans `resumes/` and registers one concrete resource per file so `resources/list` enumerates the whole corpus for discovery |
| `resume://index` | Concrete | JSON metadata for all resumes: filename, size, mtime, extension |

Resources give read-only, discovery-friendly access for generic MCP hosts (e.g. Claude Desktop) without knowing this project's tool conventions.

## 3. Server CLI and Configuration

```
python filesystem_mcp_server.py [--base-dir DIR] [--host HOST] [--port PORT]
```

| Flag | Env var | Default |
|------|---------|---------|
| `--base-dir` | `FS_TOOLS_BASE_DIR` | working directory |
| `--host` | `MCP_FS_HOST` | `127.0.0.1` |
| `--port` | `MCP_FS_PORT` | `8765` |

Precedence: CLI > env > default. Endpoints: `POST/GET /mcp` (JSON-RPC 2.0), `GET /health`.

## 4. Client Facade (`mcp_fs_client.py`)

| Class | Role |
|-------|------|
| `FileStore` (Protocol) | Sync interface: `read_file`, `write_file`, `list_files`, `search_in_file`, `watch_directory`, `batch_process` |
| `LocalFileStore` | Delegates to `fs_tools` in-process; default for offline runs and tests |
| `McpFileStore(url, timeout=30)` | Speaks MCP over Streamable HTTP; daemon-thread asyncio loop, session opened/closed in one task, sync bridge via `run_coroutine_threadsafe` |
| `McpWebSearch` | Bonus: runs `duckduckgo-mcp-server` via stdio and exposes `search(query)` |

## 5. Agent CLI Flags (`agent_cli.py`)

| Flag | Effect |
|------|--------|
| `--mcp-url URL` | MCP server URL (env `MCP_FS_URL`, default `http://127.0.0.1:8765/mcp`) |
| `--local-fs` | Force `LocalFileStore`; never touch the network |
| `--require-mcp` | Exit with an error instead of falling back if the server is unreachable |
| `--web-search` | Attach the DuckDuckGo MCP server for market context during deep screening |

Default behaviour: try `McpFileStore`; on connection failure print a warning and fall back to `LocalFileStore`.

## 6. Bonus — Multi-MCP Integration

With `--web-search`, the agent runs with **two MCP servers simultaneously**: the file-system server over Streamable HTTP and `duckduckgo-mcp-server` over stdio (keyless). During the deep-screen path (`deep_analyze`), after reading the full resume via MCP, the agent queries DDG for market context (role demand, salary signals for the candidate's stack) and appends it to the analysis. The call is wrapped in try/except: if search fails or is not enabled, screening proceeds unaffected — graceful degradation by design.
