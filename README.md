# Resume Matcher — Milestone 4: MCP Server & Agent Integration

A resume-matching system whose file-system tooling is served over the
**Model Context Protocol (MCP)**. The Milestone 1 custom file tools are now a
standalone, JSON-RPC 2.0-compliant MCP server; the Milestone 3 LangGraph
conversational agent consumes them through an MCP client facade — same
functionality, standardized architecture.

## What's here

| Component | File | Role |
|-----------|------|------|
| MCP server | `filesystem_mcp_server.py` | FastMCP (official SDK), Streamable HTTP at `/mcp`, `GET /health`. 6 tools: `read_file`, `list_files`, `write_file`, `search_in_file`, **`watch_directory`** (stateful poll cursor), **`batch_process`** (concurrent multi-file ops). Resources: `resume://index`, `resume://{filename}`, live per-file discovery. |
| Client facade | `mcp_fs_client.py` | `FileStore` protocol, `LocalFileStore` (offline), `McpFileStore` (sync bridge over Streamable HTTP), `McpWebSearch` (bonus: DuckDuckGo MCP over stdio). |
| Agent | `matching_agent.py` | LangGraph HITL agent; all runtime file I/O goes through the injected `FileStore` — no direct `fs_tools` import. |
| Entry points | `agent_cli.py`, `app.py` | CLI (`--mcp-url`, `--local-fs`, `--require-mcp`, `--web-search`) and Streamlit UI with MCP fallback handling. |

Docs: [`docs/problem_statement.md`](docs/problem_statement.md) ·
[`docs/architecture.md`](docs/architecture.md) ·
[`docs/features.md`](docs/features.md) ·
[`docs/diagrams/agent_mcp_interaction.md`](docs/diagrams/agent_mcp_interaction.md) ·
[`docs/test_scenarios.md`](docs/test_scenarios.md)

## Setup

```bash
python -m venv --system-site-packages .venv
.venv\Scripts\pip install -r requirements.txt
copy .env.example .env   # add ANTHROPIC_API_KEY for live LLM runs
```

## Run

```bash
# Terminal 1 — MCP server
.venv\Scripts\python filesystem_mcp_server.py
# health check: http://127.0.0.1:8765/health

# Terminal 2 — agent through MCP
.venv\Scripts\python agent_cli.py "senior python backend engineer" --require-mcp
# optional bonus: add --web-search (DuckDuckGo MCP, no API key)

# Streamlit UI
.venv\Scripts\python -m streamlit run app.py
```

## Demo & tests

```bash
# Narrated end-to-end demo (server + tools + watch + batch + agent):
.venv\Scripts\python scripts\demo_m4.py            # full
.venv\Scripts\python scripts\demo_m4.py --skip-agent  # tools only

# Test suite (fully offline — StubLLM, no API calls): 170 tests
.venv\Scripts\python -m pytest -q
```

Earlier milestones (M1 file tools, M2 RAG + job matcher, M3 LangGraph agent)
are included as the working baseline this milestone builds on.
