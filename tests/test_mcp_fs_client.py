"""Tests for mcp_fs_client (MCP client facade — Milestone 5).

Three layers:

* ``LocalFileStore`` parity tests — pure in-process, sandboxed to tmp_path.
* ``FileStore`` protocol conformance (runtime_checkable isinstance checks).
* ``McpFileStore`` integration — drives ONE real filesystem_mcp_server.py
  subprocess (module-scoped fixture) over streamable HTTP.
* ``McpWebSearch`` graceful degradation — bogus stdio command, no network.

Run from the project root:

    pytest tests/test_mcp_fs_client.py -q
"""

from __future__ import annotations

import json
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest

# Make the project root importable when pytest is run from anywhere.
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import fs_tools  # noqa: E402
import mcp_fs_client  # noqa: E402
from mcp_fs_client import (  # noqa: E402
    FileStore,
    LocalFileStore,
    McpFileStore,
    McpWebSearch,
)


# --- LocalFileStore parity -------------------------------------------------------


@pytest.fixture()
def sandbox(tmp_path, monkeypatch):
    """Confine fs_tools to a temp directory for LocalFileStore tests."""
    monkeypatch.setenv("FS_TOOLS_BASE_DIR", str(tmp_path))
    return tmp_path


def test_local_read_write_round_trip(sandbox):
    store = LocalFileStore()
    written = store.write_file("resumes/alice.txt", "Alice — Python developer")
    assert written["success"] is True
    assert written["bytes_written"] > 0

    result = store.read_file("resumes/alice.txt")
    assert result["success"] is True
    assert "Alice" in result["content"]
    assert result["metadata"]["extension"] == ".txt"


def test_local_read_missing_returns_error_dict(sandbox):
    store = LocalFileStore()
    result = store.read_file("ghost.txt")
    assert result["success"] is False
    assert "does not exist" in result["error"]


def test_local_list_files_wrapped_shape(sandbox):
    store = LocalFileStore()
    store.write_file("docs/a.txt", "x")
    store.write_file("docs/b.md", "y")

    result = store.list_files("docs")
    assert result["success"] is True
    assert result["count"] == 2
    assert {f["name"] for f in result["files"]} == {"a.txt", "b.md"}

    txt_only = store.list_files("docs", extension="txt")
    assert txt_only["count"] == 1
    assert txt_only["files"][0]["name"] == "a.txt"


def test_local_list_files_bad_directory_is_error_not_empty_list(sandbox):
    store = LocalFileStore()
    result = store.list_files("no-such-dir")
    assert result["success"] is False
    assert result["error"]


def test_local_search_in_file(sandbox):
    store = LocalFileStore()
    store.write_file("r.txt", "Knows Python and python well")
    result = store.search_in_file("r.txt", "python")
    assert result["success"] is True
    assert result["match_count"] == 2

    missing = store.search_in_file("nope.txt", "python")
    assert missing["success"] is False


def test_local_watch_directory_cursor(sandbox):
    store = LocalFileStore()
    store.write_file("docs/a.txt", "a")

    first = store.watch_directory("docs")
    assert first["success"] is True
    assert set(first["new"]) == {"a.txt"}
    watch_id = first["watch_id"]

    store.write_file("docs/b.txt", "b")
    second = store.watch_directory("docs", watch_id=watch_id)
    assert second["success"] is True
    assert second["new"] == ["b.txt"]
    assert second["deleted"] == []


def test_local_batch_process(sandbox):
    store = LocalFileStore()
    store.write_file("docs/a.txt", "alpha python")
    store.write_file("docs/b.txt", "beta java")

    result = store.batch_process(
        directory="docs", operation="search", keyword="python"
    )
    assert result["success"] is True
    assert result["processed"] == 2
    counts = {
        Path(p).name: r["match_count"] for p, r in result["results"].items()
    }
    assert counts == {"a.txt": 1, "b.txt": 0}


def test_local_matches_fs_tools_read(sandbox):
    """LocalFileStore.read_file must equal a direct fs_tools call."""
    fs_tools.write_file("same.txt", "identical content")
    store = LocalFileStore()
    assert store.read_file("same.txt") == dict(fs_tools.read_file("same.txt"))


# --- FileStore protocol conformance ------------------------------------------------


class FakeFileStore:
    """Minimal in-test double satisfying the FileStore protocol."""

    def read_file(self, filepath: str) -> Dict[str, Any]:
        return {"success": True, "filepath": filepath, "content": ""}

    def write_file(self, filepath: str, content: str) -> Dict[str, Any]:
        return {"success": True, "filepath": filepath, "bytes_written": 0}

    def list_files(
        self, directory: str, extension: Optional[str] = None
    ) -> Dict[str, Any]:
        return {"success": True, "files": [], "count": 0}

    def search_in_file(self, filepath: str, keyword: str) -> Dict[str, Any]:
        return {"success": True, "match_count": 0, "matches": []}

    def watch_directory(
        self,
        directory: str = ".",
        extension: Optional[str] = None,
        watch_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        return {"success": True, "watch_id": "fake", "new": []}

    def batch_process(
        self,
        filepaths: Optional[List[str]] = None,
        directory: Optional[str] = None,
        extension: Optional[str] = None,
        operation: str = "read",
        keyword: Optional[str] = None,
        max_workers: int = 4,
    ) -> Dict[str, Any]:
        return {"success": True, "results": {}}


def test_protocol_is_runtime_checkable():
    assert isinstance(LocalFileStore(), FileStore)
    assert isinstance(FakeFileStore(), FileStore)


def test_protocol_rejects_non_conforming_object():
    assert not isinstance(object(), FileStore)


# --- McpFileStore integration ------------------------------------------------------


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _wait_for_health(port: int, timeout: float = 15.0) -> bool:
    deadline = time.monotonic() + timeout
    url = f"http://127.0.0.1:{port}/health"
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2) as response:
                if response.status == 200:
                    return True
        except (urllib.error.URLError, OSError):
            time.sleep(0.25)
    return False


@pytest.fixture(scope="module")
def server_corpus(tmp_path_factory):
    """Module-scoped tmp corpus served by the server subprocess."""
    root = tmp_path_factory.mktemp("mcp_client_corpus")
    resumes = root / "resumes"
    resumes.mkdir()
    (resumes / "alice.txt").write_text(
        "Alice — senior Python developer", encoding="utf-8"
    )
    (resumes / "bob.txt").write_text("Bob — Java engineer", encoding="utf-8")
    (root / "watched").mkdir()
    (root / "watched" / "seed.txt").write_text("seed", encoding="utf-8")
    return root


@pytest.fixture(scope="module")
def mcp_server(server_corpus):
    """ONE real filesystem_mcp_server.py subprocess for all integration tests."""
    port = _free_port()
    proc = subprocess.Popen(
        [
            sys.executable,
            str(REPO_ROOT / "filesystem_mcp_server.py"),
            "--base-dir",
            str(server_corpus),
            "--port",
            str(port),
        ],
        cwd=str(REPO_ROOT),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        if not _wait_for_health(port):
            proc.terminate()
            proc.wait(timeout=10)
            pytest.fail(f"filesystem_mcp_server did not become healthy on :{port}")
        yield port
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=10)


@pytest.fixture(scope="module")
def store(mcp_server):
    """ONE long-lived McpFileStore shared by the integration tests."""
    client = McpFileStore(
        url=f"http://127.0.0.1:{mcp_server}/mcp", timeout=15.0
    )
    yield client
    client.close()


def test_mcp_store_satisfies_protocol(store):
    assert isinstance(store, FileStore)


def test_mcp_ping(store):
    assert store.ping() is True


def test_mcp_read_file_round_trip(store, server_corpus):
    on_disk = (server_corpus / "resumes" / "alice.txt").read_text(
        encoding="utf-8"
    )
    result = store.read_file("resumes/alice.txt")
    assert result["success"] is True
    assert result["content"] == on_disk
    assert result["metadata"]["extension"] == ".txt"


def test_mcp_write_file_creates_on_disk(store, server_corpus):
    result = store.write_file("out/from_client.txt", "written via MCP")
    assert result["success"] is True
    target = server_corpus / "out" / "from_client.txt"
    assert target.read_text(encoding="utf-8") == "written via MCP"


def test_mcp_list_files_wrapped_shape(store):
    result = store.list_files("resumes", extension="txt")
    assert result["success"] is True
    assert result["count"] >= 2
    names = {f["name"] for f in result["files"]}
    assert {"alice.txt", "bob.txt"} <= names


def test_mcp_search_in_file(store):
    result = store.search_in_file("resumes/alice.txt", "python")
    assert result["success"] is True
    assert result["match_count"] == 1
    assert result["matches"][0]["snippet"]


def test_mcp_watch_directory_detects_dropped_file(store, server_corpus):
    first = store.watch_directory("watched")
    assert first["success"] is True
    watch_id = first["watch_id"]
    assert "seed.txt" in first["new"]

    (server_corpus / "watched" / "dropped.txt").write_text(
        "new resume", encoding="utf-8"
    )
    second = store.watch_directory("watched", watch_id=watch_id)
    assert second["success"] is True
    assert "dropped.txt" in second["new"]


def test_mcp_batch_process_metadata(store):
    result = store.batch_process(directory="resumes", operation="metadata")
    assert result["success"] is True
    assert result["processed"] >= 2
    assert result["failed"] == 0
    for entry in result["results"].values():
        assert "content" not in entry
        assert entry["metadata"]["extension"] == ".txt"


def test_mcp_domain_error_is_structured(store):
    result = store.read_file("no-such-file.txt")
    assert result["success"] is False
    assert result["error"]


def test_mcp_close_is_idempotent_and_dead_port_raises(mcp_server):
    extra = McpFileStore(
        url=f"http://127.0.0.1:{mcp_server}/mcp", timeout=15.0
    )
    assert extra.read_file("resumes/bob.txt")["success"] is True
    extra.close()
    extra.close()  # idempotent

    dead_port = _free_port()
    with pytest.raises(ConnectionError, match="filesystem_mcp_server"):
        McpFileStore(url=f"http://127.0.0.1:{dead_port}/mcp", timeout=5.0)


def test_mcp_store_context_manager(mcp_server, server_corpus):
    with McpFileStore(
        url=f"http://127.0.0.1:{mcp_server}/mcp", timeout=15.0
    ) as ctx_store:
        assert ctx_store.read_file("resumes/alice.txt")["success"] is True


# --- McpWebSearch graceful degradation ----------------------------------------------


def test_websearch_construct_with_bogus_command_is_safe():
    search = McpWebSearch(
        command=[sys.executable, "-m", "nonexistent_module_xyz"], timeout=10.0
    )
    # Lazy connect: construction alone must not raise or spawn anything fatal.
    assert search.search("python developer resume") == ""
    # Second call short-circuits, still no raise.
    assert search.search("another query") == ""
    search.close()
    search.close()  # idempotent


def test_websearch_close_before_any_search_is_safe():
    search = McpWebSearch(
        command=[sys.executable, "-m", "nonexistent_module_xyz"], timeout=10.0
    )
    search.close()


# --- structuredContent parsing unit tests -------------------------------------------


class _FakeContent:
    def __init__(self, text: str) -> None:
        self.text = text


class _FakeResult:
    def __init__(self, structured, content, is_error=False) -> None:
        self.structuredContent = structured
        self.content = content
        self.isError = is_error


def test_parse_prefers_direct_structured_dict():
    result = _FakeResult({"success": True, "count": 1}, [])
    assert mcp_fs_client._parse_tool_result(result) == {
        "success": True,
        "count": 1,
    }


def test_parse_unwraps_result_key():
    result = _FakeResult({"result": {"success": True, "x": 1}}, [])
    assert mcp_fs_client._parse_tool_result(result) == {"success": True, "x": 1}


def test_parse_falls_back_to_content_text():
    payload = {"success": False, "error": "boom"}
    result = _FakeResult(None, [_FakeContent(json.dumps(payload))])
    assert mcp_fs_client._parse_tool_result(result) == payload


def test_parse_is_error_returns_error_dict():
    result = _FakeResult(None, [_FakeContent("tool exploded")], is_error=True)
    parsed = mcp_fs_client._parse_tool_result(result)
    assert parsed["success"] is False
    assert "tool exploded" in parsed["error"]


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
