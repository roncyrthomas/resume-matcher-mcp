"""Tests for filesystem_mcp_server (Milestone 4 — MCP filesystem server).

Unit tests exercise the plain ``_impl`` helpers directly (no MCP transport);
protocol tests drive a real FastMCP server through the SDK's in-memory
client/server session helper.

Run from the project root:

    pytest tests/test_filesystem_mcp_server.py -q
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

import pytest

# Make the project root importable when pytest is run from anywhere.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import fs_tools  # noqa: E402
import filesystem_mcp_server as srv  # noqa: E402


@pytest.fixture(autouse=True)
def sandbox(tmp_path, monkeypatch):
    """Confine fs_tools to a temp directory and reset watch state per test."""
    monkeypatch.setenv("FS_TOOLS_BASE_DIR", str(tmp_path))
    with srv._WATCHES_LOCK:
        srv._WATCHES.clear()
    yield tmp_path
    with srv._WATCHES_LOCK:
        srv._WATCHES.clear()


# --- basic impl wrappers -------------------------------------------------------


def test_read_file_impl_success(sandbox):
    fs_tools.write_file("resume.txt", "Python developer")
    result = srv._read_file_impl("resume.txt")
    assert result["success"] is True
    assert "Python developer" in result["content"]
    assert result["metadata"]["extension"] == ".txt"


def test_read_file_impl_missing_returns_error_dict(sandbox):
    result = srv._read_file_impl("ghost.txt")
    assert result["success"] is False
    assert "does not exist" in result["error"]


def test_read_file_impl_escape_rejected(sandbox):
    result = srv._read_file_impl("../outside.txt")
    assert result["success"] is False
    assert "escapes" in result["error"]


def test_list_files_impl_wraps_in_envelope(sandbox):
    fs_tools.write_file("docs/a.txt", "x")
    fs_tools.write_file("docs/b.md", "y")
    result = srv._list_files_impl("docs")
    assert result["success"] is True
    assert result["count"] == 2
    assert {f["name"] for f in result["files"]} == {"a.txt", "b.md"}

    txt_only = srv._list_files_impl("docs", extension="txt")
    assert txt_only["count"] == 1
    assert txt_only["files"][0]["name"] == "a.txt"


def test_write_file_impl_success_and_escape(sandbox):
    result = srv._write_file_impl("out/new.txt", "hello")
    assert result["success"] is True
    assert result["bytes_written"] == 5

    bad = srv._write_file_impl("../nope.txt", "x")
    assert bad["success"] is False
    assert "escapes" in bad["error"]


def test_search_in_file_impl(sandbox):
    fs_tools.write_file("r.txt", "Knows Python and python well")
    result = srv._search_in_file_impl("r.txt", "python")
    assert result["success"] is True
    assert result["match_count"] == 2

    missing = srv._search_in_file_impl("nope.txt", "python")
    assert missing["success"] is False


# --- watch_directory -----------------------------------------------------------


def test_watch_first_call_reports_all_files_as_new(sandbox):
    fs_tools.write_file("docs/a.txt", "a")
    fs_tools.write_file("docs/b.txt", "b")

    result = srv._watch_directory_impl("docs")
    assert result["success"] is True
    assert result["watch_id"]
    assert set(result["new"]) == {"a.txt", "b.txt"}
    assert result["modified"] == []
    assert result["deleted"] == []
    assert result["checked_at"]


def test_watch_detects_new_file(sandbox):
    fs_tools.write_file("docs/a.txt", "a")
    first = srv._watch_directory_impl("docs")
    watch_id = first["watch_id"]

    fs_tools.write_file("docs/b.txt", "b")
    second = srv._watch_directory_impl("docs", watch_id=watch_id)
    assert second["success"] is True
    assert second["new"] == ["b.txt"]
    assert second["modified"] == []
    assert second["deleted"] == []


def test_watch_detects_modified_file(sandbox):
    fs_tools.write_file("docs/a.txt", "a")
    first = srv._watch_directory_impl("docs")
    watch_id = first["watch_id"]

    # Bump mtime well past the snapshot (content unchanged).
    path = sandbox / "docs" / "a.txt"
    stat = path.stat()
    os.utime(path, (stat.st_atime, stat.st_mtime + 10))

    second = srv._watch_directory_impl("docs", watch_id=watch_id)
    assert second["new"] == []
    assert second["modified"] == ["a.txt"]
    assert second["deleted"] == []


def test_watch_detects_deleted_file(sandbox):
    fs_tools.write_file("docs/a.txt", "a")
    fs_tools.write_file("docs/b.txt", "b")
    first = srv._watch_directory_impl("docs")
    watch_id = first["watch_id"]

    (sandbox / "docs" / "b.txt").unlink()
    second = srv._watch_directory_impl("docs", watch_id=watch_id)
    assert second["new"] == []
    assert second["modified"] == []
    assert second["deleted"] == ["b.txt"]


def test_watch_snapshot_updates_between_polls(sandbox):
    fs_tools.write_file("docs/a.txt", "a")
    watch_id = srv._watch_directory_impl("docs")["watch_id"]

    fs_tools.write_file("docs/b.txt", "b")
    assert srv._watch_directory_impl("docs", watch_id=watch_id)["new"] == ["b.txt"]
    # Second poll after no changes: everything quiet.
    third = srv._watch_directory_impl("docs", watch_id=watch_id)
    assert third["new"] == []
    assert third["modified"] == []
    assert third["deleted"] == []


def test_watch_two_watches_are_isolated(sandbox):
    fs_tools.write_file("docs/a.txt", "a")
    w1 = srv._watch_directory_impl("docs")["watch_id"]
    w2 = srv._watch_directory_impl("docs")["watch_id"]
    assert w1 != w2

    fs_tools.write_file("docs/b.txt", "b")
    assert srv._watch_directory_impl("docs", watch_id=w1)["new"] == ["b.txt"]
    # w1's poll must not consume w2's pending change.
    assert srv._watch_directory_impl("docs", watch_id=w2)["new"] == ["b.txt"]


def test_watch_unknown_id_errors(sandbox):
    result = srv._watch_directory_impl("docs", watch_id="not-a-real-id")
    assert result["success"] is False
    assert "unknown watch_id" in result["error"]


def test_watch_missing_directory_errors(sandbox):
    result = srv._watch_directory_impl("ghost")
    assert result["success"] is False
    assert result["error"]


def test_watch_extension_filter(sandbox):
    fs_tools.write_file("docs/a.txt", "a")
    fs_tools.write_file("docs/b.md", "b")
    first = srv._watch_directory_impl("docs", extension="txt")
    assert set(first["new"]) == {"a.txt"}


# --- batch_process ---------------------------------------------------------------


def test_batch_read_explicit_filepaths(sandbox):
    fs_tools.write_file("r1.txt", "alpha resume")
    fs_tools.write_file("r2.txt", "beta resume")

    result = srv._batch_process_impl(filepaths=["r1.txt", "r2.txt"])
    assert result["success"] is True
    assert result["operation"] == "read"
    assert result["processed"] == 2
    assert result["failed"] == 0
    assert "alpha resume" in result["results"]["r1.txt"]["content"]
    assert "beta resume" in result["results"]["r2.txt"]["content"]


def test_batch_directory_and_extension_resolution(sandbox):
    fs_tools.write_file("docs/a.txt", "aaa")
    fs_tools.write_file("docs/b.txt", "bbb")
    fs_tools.write_file("docs/c.md", "ccc")

    result = srv._batch_process_impl(directory="docs", extension="txt")
    assert result["success"] is True
    assert result["processed"] == 2
    names = {Path(p).name for p in result["results"]}
    assert names == {"a.txt", "b.txt"}


def test_batch_metadata_operation_omits_content(sandbox):
    fs_tools.write_file("r1.txt", "some content")
    result = srv._batch_process_impl(filepaths=["r1.txt"], operation="metadata")
    assert result["success"] is True
    entry = result["results"]["r1.txt"]
    assert entry["success"] is True
    assert "content" not in entry
    assert entry["metadata"]["extension"] == ".txt"


def test_batch_search_requires_keyword(sandbox):
    fs_tools.write_file("r1.txt", "python dev")
    result = srv._batch_process_impl(filepaths=["r1.txt"], operation="search")
    assert result["success"] is False
    assert "keyword" in result["error"]


def test_batch_search_operation(sandbox):
    fs_tools.write_file("r1.txt", "python dev")
    fs_tools.write_file("r2.txt", "java dev")
    result = srv._batch_process_impl(
        filepaths=["r1.txt", "r2.txt"], operation="search", keyword="python"
    )
    assert result["success"] is True
    assert result["results"]["r1.txt"]["match_count"] == 1
    assert result["results"]["r2.txt"]["match_count"] == 0


def test_batch_partial_failure_still_succeeds(sandbox):
    fs_tools.write_file("good.txt", "fine")
    result = srv._batch_process_impl(filepaths=["good.txt", "missing.txt"])
    assert result["success"] is True
    assert result["processed"] == 1
    assert result["failed"] == 1
    assert result["results"]["missing.txt"]["success"] is False


def test_batch_truncates_large_content(sandbox):
    fs_tools.write_file("big.txt", "x" * 5000)
    result = srv._batch_process_impl(filepaths=["big.txt"])
    entry = result["results"]["big.txt"]
    assert entry["truncated"] is True
    assert len(entry["content"]) == srv.MAX_BATCH_CONTENT_CHARS


def test_batch_no_targets_errors(sandbox):
    neither = srv._batch_process_impl()
    assert neither["success"] is False

    empty_dir = srv._batch_process_impl(directory="docs")
    assert empty_dir["success"] is False


def test_batch_unknown_operation_errors(sandbox):
    fs_tools.write_file("r1.txt", "x")
    result = srv._batch_process_impl(filepaths=["r1.txt"], operation="explode")
    assert result["success"] is False
    assert "operation" in result["error"]


# --- review-fix regressions -------------------------------------------------------


def test_watch_registry_is_capped_with_oldest_evicted(sandbox):
    fs_tools.write_file("docs/a.txt", "a")
    first_id = srv._watch_directory_impl("docs")["watch_id"]
    for _ in range(srv.MAX_WATCHES):
        assert srv._watch_directory_impl("docs")["success"] is True

    with srv._WATCHES_LOCK:
        assert len(srv._WATCHES) == srv.MAX_WATCHES
    # The very first watch was the eviction victim.
    result = srv._watch_directory_impl("docs", watch_id=first_id)
    assert result["success"] is False
    assert "unknown watch_id" in result["error"]


def test_watch_errors_when_watched_directory_vanishes(sandbox):
    fs_tools.write_file("docs/a.txt", "a")
    watch_id = srv._watch_directory_impl("docs")["watch_id"]

    import shutil

    shutil.rmtree(sandbox / "docs")
    result = srv._watch_directory_impl("docs", watch_id=watch_id)
    assert result["success"] is False
    assert "no longer exists" in result["error"]


def test_batch_duplicate_filepaths_deduped(sandbox):
    fs_tools.write_file("r1.txt", "alpha")
    result = srv._batch_process_impl(filepaths=["r1.txt", "r1.txt", "r1.txt"])
    assert result["success"] is True
    assert result["processed"] == 1
    assert result["failed"] == 0
    assert list(result["results"]) == ["r1.txt"]


def test_batch_max_workers_clamped(sandbox):
    fs_tools.write_file("r1.txt", "alpha")
    # Absurd values must neither explode nor spawn unbounded threads.
    huge = srv._batch_process_impl(filepaths=["r1.txt"], max_workers=10_000)
    assert huge["success"] is True
    zero = srv._batch_process_impl(filepaths=["r1.txt"], max_workers=0)
    assert zero["success"] is True


def test_import_has_no_filesystem_side_effect(sandbox):
    # The lazy `mcp` module attribute builds a server on access, not import.
    import importlib

    module = importlib.import_module("filesystem_mcp_server")
    assert "mcp" not in vars(module)
    assert module.mcp is not None  # __getattr__ path still works


# --- MCP protocol (in-memory session) --------------------------------------------

EXPECTED_TOOLS = {
    "read_file",
    "list_files",
    "write_file",
    "search_in_file",
    "watch_directory",
    "batch_process",
}


def _make_corpus(tmp_path: Path) -> None:
    resumes = tmp_path / "resumes"
    resumes.mkdir(exist_ok=True)
    (resumes / "alice.txt").write_text("Alice — senior Python developer", encoding="utf-8")
    (resumes / "bob.txt").write_text("Bob — Java engineer", encoding="utf-8")


def _run_protocol(server, coro_fn):
    """Drive *coro_fn(session)* against *server* over an in-memory transport."""
    from mcp.shared.memory import create_connected_server_and_client_session

    async def runner():
        async with create_connected_server_and_client_session(
            server._mcp_server, raise_exceptions=True
        ) as session:
            return await coro_fn(session)

    return asyncio.run(runner())


def test_protocol_list_tools(sandbox):
    _make_corpus(sandbox)
    server = srv.create_server(base_dir=str(sandbox))

    async def scenario(session):
        return await session.list_tools()

    result = _run_protocol(server, scenario)
    names = {tool.name for tool in result.tools}
    assert EXPECTED_TOOLS <= names
    # Docstrings must surface as discovery descriptions.
    by_name = {tool.name: tool for tool in result.tools}
    assert by_name["read_file"].description


def test_protocol_call_tool_read_file(sandbox):
    _make_corpus(sandbox)
    server = srv.create_server(base_dir=str(sandbox))

    async def scenario(session):
        return await session.call_tool(
            "read_file", {"filepath": "resumes/alice.txt"}
        )

    result = _run_protocol(server, scenario)
    assert result.isError is False
    text = result.content[0].text
    assert "Alice" in text
    payload = json.loads(text)
    assert payload["success"] is True


def test_protocol_call_tool_domain_error_is_structured(sandbox):
    _make_corpus(sandbox)
    server = srv.create_server(base_dir=str(sandbox))

    async def scenario(session):
        return await session.call_tool("read_file", {"filepath": "nope.txt"})

    result = _run_protocol(server, scenario)
    # Domain failures come back as structured dicts, not protocol errors.
    assert result.isError is False
    payload = json.loads(result.content[0].text)
    assert payload["success"] is False


def test_protocol_list_resources(sandbox):
    _make_corpus(sandbox)
    server = srv.create_server(base_dir=str(sandbox))

    async def scenario(session):
        return await session.list_resources()

    result = _run_protocol(server, scenario)
    uris = {str(r.uri) for r in result.resources}
    assert "resume://index" in uris
    assert any("alice.txt" in u for u in uris)
    assert any("bob.txt" in u for u in uris)


def test_protocol_read_resource_file_and_index(sandbox):
    _make_corpus(sandbox)
    server = srv.create_server(base_dir=str(sandbox))
    from pydantic import AnyUrl

    async def scenario(session):
        file_result = await session.read_resource(AnyUrl("resume://alice.txt"))
        index_result = await session.read_resource(AnyUrl("resume://index"))
        return file_result, index_result

    file_result, index_result = _run_protocol(server, scenario)
    assert "Alice" in file_result.contents[0].text

    index = json.loads(index_result.contents[0].text)
    assert {entry["name"] for entry in index} == {"alice.txt", "bob.txt"}
    assert all("size" in entry and "modified" in entry for entry in index)


def test_protocol_list_resources_tracks_live_directory(sandbox):
    _make_corpus(sandbox)
    server = srv.create_server(base_dir=str(sandbox))

    # Mutate the corpus AFTER server creation: add carol, remove bob.
    (sandbox / "resumes" / "carol.txt").write_text("Carol — Go dev", encoding="utf-8")
    (sandbox / "resumes" / "bob.txt").unlink()

    async def scenario(session):
        return await session.list_resources()

    result = _run_protocol(server, scenario)
    uris = {str(r.uri) for r in result.resources}
    assert any("carol.txt" in u for u in uris), "new file must be discoverable"
    assert not any("bob.txt" in u for u in uris), "deleted file must be dropped"
    assert "resume://index" in uris


def test_protocol_resource_template_covers_new_files(sandbox):
    _make_corpus(sandbox)
    server = srv.create_server(base_dir=str(sandbox))
    # File added AFTER server creation: no concrete resource, template serves it.
    (sandbox / "resumes" / "carol.txt").write_text("Carol — Go dev", encoding="utf-8")
    from pydantic import AnyUrl

    async def scenario(session):
        return await session.read_resource(AnyUrl("resume://carol.txt"))

    result = _run_protocol(server, scenario)
    assert "Carol" in result.contents[0].text


# --- config resolution --------------------------------------------------------------


def test_resolve_config_precedence(monkeypatch, tmp_path):
    monkeypatch.setenv("FS_TOOLS_BASE_DIR", str(tmp_path))
    monkeypatch.setenv("MCP_FS_HOST", "0.0.0.0")
    monkeypatch.setenv("MCP_FS_PORT", "9999")

    # Env wins over defaults.
    config = srv.resolve_config([])
    assert config.base_dir == str(tmp_path)
    assert config.host == "0.0.0.0"
    assert config.port == 9999

    # CLI wins over env.
    override = tmp_path / "other"
    override.mkdir()
    config = srv.resolve_config(
        ["--base-dir", str(override), "--host", "127.0.0.1", "--port", "8123"]
    )
    assert config.base_dir == str(override)
    assert config.host == "127.0.0.1"
    assert config.port == 8123


def test_resolve_config_defaults(monkeypatch):
    monkeypatch.delenv("MCP_FS_HOST", raising=False)
    monkeypatch.delenv("MCP_FS_PORT", raising=False)
    config = srv.resolve_config([])
    assert config.host == "127.0.0.1"
    assert config.port == 8765
