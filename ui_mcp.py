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
        path = st.text_input(
            "filepath", key="pg_read_path",
            placeholder="resumes/<name>.txt — a file, not a directory",
        )
        if st.button("Call read_file", key="pg_read_go",
                     disabled=not (path or "").strip()):
            result = store.read_file(path.strip())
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
        path = st.text_input(
            "filepath", key="pg_search_path",
            placeholder="resumes/<name>.txt — a file, not a directory",
        )
        keyword = st.text_input("keyword", "python", key="pg_search_kw")
        if st.button("Call search_in_file", key="pg_search_go",
                     disabled=not (path or "").strip()):
            result = store.search_in_file(path.strip(), keyword)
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
