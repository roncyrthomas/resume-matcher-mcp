"""Traffic recording for the MCP dashboard.

``RecordingFileStore`` decorates any :class:`mcp_fs_client.FileStore` and
appends one immutable :class:`TrafficEntry` per tool call to a caller-owned
deque (bounded by the caller, e.g. ``deque(maxlen=200)``). Both the agent's
calls and the dashboard playground's calls flow through the same wrapper, so
one log captures all MCP traffic.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Deque, Dict, List, Optional

_ARG_TRUNCATE = 200
_RESULT_TRUNCATE = 2000


@dataclass(frozen=True)
class TrafficEntry:
    """One recorded FileStore call. Immutable once appended."""

    seq: int
    tool: str
    arguments: Dict[str, Any]
    success: bool
    duration_ms: float
    result_summary: str
    result: Dict[str, Any]


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"… (+{len(text) - limit:,} chars)"


def _clean_arguments(arguments: Dict[str, Any]) -> Dict[str, Any]:
    """Drop Nones and truncate long strings for display."""
    cleaned: Dict[str, Any] = {}
    for key, value in arguments.items():
        if value is None:
            continue
        cleaned[key] = (
            _truncate(value, _ARG_TRUNCATE) if isinstance(value, str) else value
        )
    return cleaned


def _summarize(tool: str, result: Dict[str, Any]) -> str:
    """One human-readable line describing the call outcome."""
    if not result.get("success"):
        return _truncate(str(result.get("error", "failed")), 120)
    if tool == "read_file":
        return f"{len(str(result.get('content', ''))):,} chars read"
    if tool == "write_file":
        return f"{result.get('bytes_written', '?')} bytes written"
    if tool == "list_files":
        files = result.get("files")
        return f"{len(files)} files" if isinstance(files, list) else "listed"
    if tool == "search_in_file":
        return f"{result.get('match_count', 0)} matches"
    if tool == "watch_directory":
        parts = [
            f"{key}: {len(result[key])}"
            for key in ("new", "modified", "deleted")
            if isinstance(result.get(key), list)
        ]
        return ", ".join(parts) if parts else "watch polled"
    if tool == "batch_process":
        return (
            f"{result.get('processed', '?')} processed, "
            f"{result.get('failed', '?')} failed"
        )
    return "ok"


class RecordingFileStore:
    """FileStore decorator that logs every call as a :class:`TrafficEntry`.

    Args:
        store: The real store (``McpFileStore`` or ``LocalFileStore``).
        log: Caller-owned deque; the wrapper only ever appends to it.
    """

    def __init__(self, store: Any, log: Deque[TrafficEntry]) -> None:
        self._store = store
        self._log = log
        self._seq = 0

    @property
    def wrapped(self) -> Any:
        """The undecorated store (for status/discovery display)."""
        return self._store

    # -- recording core ----------------------------------------------------------

    def _call(self, tool: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        start = time.perf_counter()
        result: Dict[str, Any] = getattr(self._store, tool)(**arguments)
        duration_ms = (time.perf_counter() - start) * 1000.0

        self._seq += 1
        display_result = dict(result)
        content = display_result.get("content")
        if isinstance(content, str):
            display_result["content"] = _truncate(content, _RESULT_TRUNCATE)
        self._log.append(
            TrafficEntry(
                seq=self._seq,
                tool=tool,
                arguments=_clean_arguments(arguments),
                success=bool(result.get("success")),
                duration_ms=duration_ms,
                result_summary=_summarize(tool, result),
                result=display_result,
            )
        )
        return result

    # -- FileStore protocol --------------------------------------------------------

    def read_file(self, filepath: str) -> Dict[str, Any]:
        return self._call("read_file", {"filepath": filepath})

    def write_file(self, filepath: str, content: str) -> Dict[str, Any]:
        return self._call("write_file", {"filepath": filepath, "content": content})

    def list_files(
        self, directory: str, extension: Optional[str] = None
    ) -> Dict[str, Any]:
        return self._call(
            "list_files", {"directory": directory, "extension": extension}
        )

    def search_in_file(self, filepath: str, keyword: str) -> Dict[str, Any]:
        return self._call(
            "search_in_file", {"filepath": filepath, "keyword": keyword}
        )

    def watch_directory(
        self,
        directory: str = ".",
        extension: Optional[str] = None,
        watch_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        return self._call(
            "watch_directory",
            {"directory": directory, "extension": extension, "watch_id": watch_id},
        )

    def batch_process(
        self,
        filepaths: Optional[List[str]] = None,
        directory: Optional[str] = None,
        extension: Optional[str] = None,
        operation: str = "read",
        keyword: Optional[str] = None,
        max_workers: int = 4,
    ) -> Dict[str, Any]:
        return self._call(
            "batch_process",
            {
                "filepaths": filepaths,
                "directory": directory,
                "extension": extension,
                "operation": operation,
                "keyword": keyword,
                "max_workers": max_workers,
            },
        )

    # -- passthrough (ping/close/discovery, not recorded as traffic) ---------------

    def __getattr__(self, name: str) -> Any:
        return getattr(self._store, name)
