"""Offline tests for the RecordingFileStore traffic-log decorator."""

from __future__ import annotations

import sys
from collections import deque
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from mcp_fs_client import FileStore, LocalFileStore  # noqa: E402
from mcp_traffic import RecordingFileStore, TrafficEntry  # noqa: E402


@pytest.fixture()
def sandbox(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("FS_TOOLS_BASE_DIR", str(tmp_path))
    return tmp_path


def make_store(log):
    return RecordingFileStore(LocalFileStore(), log)


def test_satisfies_filestore_protocol(sandbox):
    assert isinstance(make_store(deque()), FileStore)


def test_read_file_is_recorded(sandbox):
    (sandbox / "a.txt").write_text("hello world", encoding="utf-8")
    log = deque(maxlen=200)
    store = make_store(log)
    result = store.read_file("a.txt")
    assert result["success"] is True
    assert len(log) == 1
    entry = log[0]
    assert entry.tool == "read_file"
    assert entry.arguments == {"filepath": "a.txt"}
    assert entry.success is True
    assert entry.seq == 1
    assert entry.duration_ms >= 0
    assert "chars" in entry.result_summary


def test_failure_recorded_not_raised(sandbox):
    log = deque(maxlen=200)
    store = make_store(log)
    result = store.read_file("missing.txt")
    assert result["success"] is False
    assert log[0].success is False
    assert log[0].result_summary  # the error text becomes the summary


def test_write_content_truncated_in_arguments(sandbox):
    log = deque(maxlen=200)
    store = make_store(log)
    store.write_file("out.txt", "x" * 500)
    recorded = log[0].arguments["content"]
    assert len(recorded) < 500
    assert recorded.startswith("x" * 200)


def test_seq_increments_and_maxlen_bounds(sandbox):
    (sandbox / "a.txt").write_text("hi", encoding="utf-8")
    log = deque(maxlen=3)
    store = make_store(log)
    for _ in range(5):
        store.read_file("a.txt")
    assert len(log) == 3
    assert [e.seq for e in log] == [3, 4, 5]


def test_all_six_methods_delegate_and_record(sandbox):
    (sandbox / "docs").mkdir()
    (sandbox / "docs" / "a.txt").write_text("python here", encoding="utf-8")
    log = deque(maxlen=200)
    store = make_store(log)
    store.read_file("docs/a.txt")
    store.write_file("docs/b.txt", "content")
    store.list_files("docs")
    store.search_in_file("docs/a.txt", "python")
    watch = store.watch_directory("docs")
    store.watch_directory("docs", watch_id=watch.get("watch_id"))
    store.batch_process(directory="docs", operation="metadata")
    tools = [e.tool for e in log]
    assert tools == [
        "read_file", "write_file", "list_files", "search_in_file",
        "watch_directory", "watch_directory", "batch_process",
    ]
    assert all(e.success for e in log)


def test_passthrough_of_non_filestore_attrs(sandbox):
    class PingableStore(LocalFileStore):
        def ping(self):
            return True

        def list_tools(self):
            return [{"name": "read_file"}]

    log = deque(maxlen=200)
    store = RecordingFileStore(PingableStore(), log)
    assert store.ping() is True
    assert store.list_tools() == [{"name": "read_file"}]
    assert len(log) == 0  # passthrough calls are not traffic
    assert isinstance(store.wrapped, PingableStore)


def test_entries_are_immutable(sandbox):
    (sandbox / "a.txt").write_text("hi", encoding="utf-8")
    log = deque(maxlen=200)
    make_store(log).read_file("a.txt")
    with pytest.raises(AttributeError):
        log[0].tool = "hacked"
