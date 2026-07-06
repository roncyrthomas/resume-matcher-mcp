# Agent ↔ MCP Interaction Diagrams

Two views of Milestone 4: (a) a sequence diagram of one interactive session showing every MCP exchange on the wire, and (b) the LangGraph state machine annotated with which states perform MCP calls.

## (a) Sequence — user, agent, and MCP servers

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant CLI as agent_cli.py
    participant Agent as MatchingAgent<br/>(LangGraph nodes)
    participant FS as McpFileStore<br/>(mcp_fs_client.py)
    participant SRV as filesystem_mcp_server.py<br/>(HTTP /mcp)
    participant DDG as duckduckgo-mcp-server<br/>(stdio)

    User->>CLI: run with --mcp-url [--web-search]
    CLI->>FS: McpFileStore(url, timeout=30)
    FS->>SRV: initialize (JSON-RPC 2.0)
    SRV-->>FS: capabilities (tools, resources)
    FS->>SRV: notifications/initialized
    Note over CLI,FS: if unreachable → warn, fall back to LocalFileStore<br/>(--require-mcp → exit instead)
    opt --web-search (bonus)
        CLI->>DDG: spawn subprocess + initialize (stdio)
    end

    User->>CLI: job description
    CLI->>Agent: invoke graph
    Note over Agent: parse_jd → extract_requirements →<br/>search_resumes → rank_candidates →<br/>summarize_shortlist → generate_report<br/>(retrieval uses local Chroma index — no MCP)
    Agent-->>User: report + shortlist

    loop human_feedback (HITL interrupt)
        Agent-->>User: interrupt: refine / compare / interview /<br/>screen / explain / chat / done?
        User->>Agent: command

        alt screen (deep screen, fan-out per candidate via Send)
            par for each shortlisted candidate
                Agent->>FS: fs.read_file("resumes/<candidate>")  ⟵ deep_analyze
                FS->>SRV: tools/call read_file
                SRV-->>FS: {"success": true, "content": ...}
                FS-->>Agent: extracted resume text
                opt web market context (bonus, try/except)
                    Agent->>DDG: tools/call search (role + stack)
                    DDG-->>Agent: results (failure → skip, degrade gracefully)
                end
            end
            Note over Agent: screen_collect merges analyses → human_feedback
        else refine / compare / interview / explain / chat
            Note over Agent: no file I/O — LLM + ranked state only
        end
    end

    User->>Agent: done (+ decision notes)
    Agent->>FS: fs.write_file("decision_log.md", ...)  ⟵ write_decision_log
    FS->>SRV: tools/call write_file
    SRV-->>FS: {"success": true, "bytes_written": ...}
    Agent-->>User: final report, session ends
```

Key exchanges: `initialize` happens once per session at client construction; `tools/call read_file` fires once per candidate inside the deep-screen fan-out; `tools/call write_file` fires once at session end for the decision log. All file-server traffic is JSON-RPC 2.0 over Streamable HTTP; the bonus search lane is JSON-RPC 2.0 over stdio.

## (b) State machine — LangGraph flow with MCP call sites

Node names and edge labels mirror the M3 graph (see `matching_agent.py`); nodes that perform MCP calls are highlighted.

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	parse_jd(parse_jd)
	extract_requirements(extract_requirements)
	search_resumes(search_resumes)
	rank_candidates(rank_candidates)
	summarize_shortlist(summarize_shortlist)
	generate_report(generate_report)
	human_feedback(human_feedback<br/><i>HITL interrupt</i>)
	compare(compare)
	interview(interview)
	screen(screen)
	deep_analyze("deep_analyze<br/>🔌 tools/call read_file<br/>🔌 DDG search (optional)"):::mcp
	screen_collect(screen_collect)
	write_log("write_decision_log<br/>🔌 tools/call write_file"):::mcp
	__end__([<p>__end__</p>]):::last
	__start__ --> parse_jd;
	parse_jd --> extract_requirements;
	extract_requirements --> search_resumes;
	search_resumes --> rank_candidates;
	rank_candidates --> summarize_shortlist;
	summarize_shortlist --> generate_report;
	generate_report --> human_feedback;
	human_feedback -. &nbsp;refine&nbsp; .-> extract_requirements;
	human_feedback -.-> compare;
	human_feedback -.-> interview;
	human_feedback -. &nbsp;screen&nbsp; .-> screen;
	human_feedback -. &nbsp;done&nbsp; .-> write_log;
	compare --> human_feedback;
	interview --> human_feedback;
	screen -. &nbsp;Send per candidate&nbsp; .-> deep_analyze;
	deep_analyze --> screen_collect;
	screen_collect --> human_feedback;
	write_log --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
	classDef mcp fill:#ffe9c7,stroke:#e08a00,line-height:1.2
```

### MCP call sites by state

| State | MCP activity | Server / transport |
|-------|--------------|--------------------|
| `parse_jd` … `generate_report` | None — retrieval/ranking use the local Chroma index (offline pipeline, see refactor boundary in `architecture.md`) | — |
| `human_feedback` | None — LangGraph `interrupt`; routes on user command (`refine`, `compare`, `interview`, `screen`, `explain`, `chat`, `done`) | — |
| `deep_analyze` (fan-out via `Send`) | `engine.fs.read_file(...)` → `tools/call read_file`; optional DDG `search` for market context (try/except, degrades gracefully) | filesystem server / Streamable HTTP; DDG / stdio |
| `screen_collect` | None — merges per-candidate analyses | — |
| `write_decision_log` (on `done`) | `fs.write_file("decision_log.md", ...)` → `tools/call write_file` | filesystem server / Streamable HTTP |

`explain` and `chat` are handled within the `human_feedback` routing loop and touch no files. With `--local-fs` (or fallback), the highlighted states call `LocalFileStore` instead — identical interface, no network.
