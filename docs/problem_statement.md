# Problem Statement — Milestone 4: MCP Integration

## Background

Milestones 1–3 produced a working resume-matching stack:

| Milestone | Deliverable | Key modules |
|-----------|-------------|-------------|
| M1 | Sandboxed file-system tools | `fs_tools.py` (`read_file`, `list_files`, `write_file`, `search_in_file`) |
| M2 | Hybrid retrieval and ranking | `resume_rag.py`, `job_matcher.py` (semantic + BM25 over ChromaDB) |
| M3 | LangGraph matching agent with HITL | `matching_agent.py`, `agent_cli.py`, `agent_llm.py` |

The M1 tools work, but they are **library functions private to this codebase**. The M3 agent calls them via `import fs_tools` — a direct Python import.

## The Problem

Direct-import tooling has four structural weaknesses:

1. **Tight coupling.** `matching_agent.py` is bound to one concrete implementation in one process. The tools cannot be reused by another agent, another host (Claude Desktop, an IDE, a different framework), or another language without copying code.
2. **No discovery.** A client has no way to ask "what tools exist, what are their parameters, what do they return?" Tool contracts live only in Python docstrings; nothing is machine-readable.
3. **No standard protocol.** Each tool returns an ad-hoc dict. There is no shared envelope for requests, responses, errors, or capability negotiation — every new consumer must learn the private conventions.
4. **No process boundary.** Tools and agent share one process, so the file-system surface cannot be deployed, sandboxed, scaled, or monitored independently of the agent.

## The Solution: Model Context Protocol (MCP)

MCP is an open standard that puts a **JSON-RPC 2.0** protocol between AI applications (clients/hosts) and capability providers (servers). Adopting it resolves each weakness:

| Weakness | MCP answer |
|----------|-----------|
| Tight coupling | Tools live in a standalone server (`filesystem_mcp_server.py`); any MCP-capable host can connect over Streamable HTTP |
| No discovery | `tools/list` and `resources/list` return machine-readable schemas generated from the tool signatures |
| No standard protocol | JSON-RPC 2.0 request/response/error framing, `initialize` capability negotiation — spec compliance by construction via the official `mcp` Python SDK |
| No process boundary | Server is a separately configured, separately deployable process with its own sandbox root, host/port, and `/health` endpoint |

## Scope of Milestone 4

**Part A — MCP server (50%).** `filesystem_mcp_server.py` built on `mcp.server.fastmcp.FastMCP`:

- Exposes the four M1 tools as MCP tools.
- Adds two new capabilities: `watch_directory` (poll-cursor monitoring for new/changed resumes) and `batch_process` (concurrent multi-file read/metadata/search).
- Exposes resumes as MCP **resources** (`resume://{filename}`, plus a `resume://index` metadata resource) discoverable via `resources/list`.
- Proper error handling on two tiers (structured domain results vs. protocol-level `isError` results) and layered configuration (CLI > environment > defaults).

**Part B — agent refactor (30%).** `matching_agent.py` no longer imports `fs_tools`. It performs runtime file I/O through a `FileStore` abstraction (`mcp_fs_client.py`), whose `McpFileStore` implementation speaks MCP over HTTP. Behaviour is unchanged: same graph, same nodes, same HITL loop.

**Bonus.** Multi-MCP integration: a second MCP server (`duckduckgo-mcp-server`, stdio transport) adds live web-search market context during deep candidate screening.

**Also delivered:** architecture and feature docs, agent↔MCP interaction diagrams (sequence + state machine), design spec, and test scenarios.

## Goals and Success Criteria (mapped to rubric)

| # | Goal | Success criterion | Rubric area |
|---|------|-------------------|-------------|
| 1 | JSON-RPC 2.0 compliance | Server built on official MCP SDK; `initialize`/`tools/*`/`resources/*` verified via in-memory protocol tests and a live HTTP integration test | Part A |
| 2 | Full M1 tool parity | All four tools callable via `tools/call` with identical sandbox guarantees and structured results | Part A |
| 3 | New capabilities | `watch_directory` detects new/modified/deleted files across polls; `batch_process` processes N files concurrently with partial-failure isolation | Part A |
| 4 | Resource discovery | `resources/list` enumerates every resume; `resources/read` returns extracted text; `resume://index` returns corpus metadata | Part A |
| 5 | Configuration management | `--base-dir/--host/--port` CLI flags override `FS_TOOLS_BASE_DIR`/`MCP_FS_HOST`/`MCP_FS_PORT` env vars, which override defaults | Part A |
| 6 | Error handling | Domain failures return `{"success": false, "error": ...}`; invalid arguments raise → MCP `isError` result; protocol errors handled by SDK | Part A |
| 7 | Agent decoupling | `matching_agent.py` contains no `import fs_tools`; all runtime I/O via `FileStore` protocol; agent behaviour unchanged (existing M3 tests pass with `LocalFileStore`) | Part B |
| 8 | Same functionality over MCP | End-to-end run with `--mcp-url` produces the same shortlist/report flow as local mode | Part B |
| 9 | Multi-MCP (bonus) | `--web-search` attaches DuckDuckGo MCP server via stdio; deep screen enriches analyses; failure degrades gracefully | Bonus |
| 10 | Documentation & diagrams | This package: problem statement, architecture, features, spec, sequence + state diagrams | Deliverables |

## Non-Goals

- **Migrating the RAG indexing pipeline to MCP.** `job_matcher.py`/`resume_rag.py` keep local `fs_tools`: indexing is an offline batch pipeline with process-local ChromaDB persistence, not part of the agent's runtime I/O surface (rationale in `architecture.md`).
- Authentication/TLS on the MCP endpoint (server binds to loopback by default; noted under production readiness).
- Changing ranking, prompting, or graph topology — M4 is a transport/integration milestone.
