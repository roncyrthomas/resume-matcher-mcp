"""mcp_fs_client.py — MCP client facade for the resume filesystem server.

Provides a uniform, *synchronous* ``FileStore`` interface with two
interchangeable implementations plus a web-search sidecar:

* :class:`LocalFileStore` — in-process; delegates straight to ``fs_tools``
  and to the server's plain ``_impl`` functions (no network, no MCP).
* :class:`McpFileStore` — talks to a running ``filesystem_mcp_server.py``
  over the streamable HTTP transport at ``/mcp``.
* :class:`McpWebSearch` — DuckDuckGo web search over a stdio MCP server
  (``python -m duckduckgo_mcp_server.server``); degrades gracefully to
  empty results when the server or network is unavailable.

Design notes
------------
The MCP SDK is async-first while callers (e.g. a matching agent) are
synchronous, so each network-backed class runs a background daemon thread
hosting its own asyncio event loop. Crucially, the transport and session
context managers are opened and closed inside a SINGLE long-lived
coroutine on that loop: anyio cancel scopes must enter and exit in the
same task, which is strictly enforced on Windows. Sync methods submit
``session.call_tool`` coroutines with ``asyncio.run_coroutine_threadsafe``.

Result parsing prefers ``CallToolResult.structuredContent`` (mcp 1.x
populates it for dict-returning tools; plain non-object returns arrive
wrapped under a ``"result"`` key) and falls back to parsing the first
text content block as JSON.
"""

from __future__ import annotations

import asyncio
import json
import sys
import threading
from typing import Any, Dict, List, Optional, Protocol, Sequence, runtime_checkable

import fs_tools

# --- Constants -----------------------------------------------------------------

DEFAULT_MCP_URL = "http://127.0.0.1:8765/mcp"
DEFAULT_TIMEOUT = 30.0
THREAD_JOIN_TIMEOUT = 5.0
DDG_SERVER_MODULE = "duckduckgo_mcp_server.server"
DDG_SEARCH_TOOL = "search"
CONNECT_HINT = "is filesystem_mcp_server.py running?"


# --- FileStore protocol ----------------------------------------------------------


@runtime_checkable
class FileStore(Protocol):
    """Structural interface shared by local and MCP-backed file stores.

    All methods are synchronous and return the structured ``{"success": ...}``
    dicts produced by the filesystem MCP server tools. ``list_files`` returns
    the wrapped ``{"success", "files", "count"}`` envelope (not the bare list
    of ``fs_tools.list_files``).
    """

    def read_file(self, filepath: str) -> Dict[str, Any]:
        """Read a file and return ``{success, filepath, content, metadata}``."""
        ...

    def write_file(self, filepath: str, content: str) -> Dict[str, Any]:
        """Write text and return ``{success, filepath, bytes_written}``."""
        ...

    def list_files(
        self, directory: str, extension: Optional[str] = None
    ) -> Dict[str, Any]:
        """List a directory and return ``{success, files, count}``."""
        ...

    def search_in_file(self, filepath: str, keyword: str) -> Dict[str, Any]:
        """Search a file and return ``{success, match_count, matches, ...}``."""
        ...

    def watch_directory(
        self,
        directory: str = ".",
        extension: Optional[str] = None,
        watch_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Create or poll a directory watch cursor."""
        ...

    def batch_process(
        self,
        filepaths: Optional[List[str]] = None,
        directory: Optional[str] = None,
        extension: Optional[str] = None,
        operation: str = "read",
        keyword: Optional[str] = None,
        max_workers: int = 4,
    ) -> Dict[str, Any]:
        """Process many files concurrently; per-file failures never raise."""
        ...


# --- LocalFileStore ---------------------------------------------------------------


class LocalFileStore:
    """In-process :class:`FileStore` with no network dependency.

    Delegates read/write/search to ``fs_tools`` directly and
    watch/batch to the server's plain ``_impl`` functions. The server
    module is imported lazily inside those methods because importing
    ``filesystem_mcp_server`` builds a module-level FastMCP instance
    (it scans ``resumes/`` for resources) — a side effect this class
    should not trigger unless watch/batch is actually used.
    """

    def read_file(self, filepath: str) -> Dict[str, Any]:
        """Read a resume file via ``fs_tools.read_file``."""
        return dict(fs_tools.read_file(filepath))

    def write_file(self, filepath: str, content: str) -> Dict[str, Any]:
        """Write UTF-8 text via ``fs_tools.write_file``."""
        return dict(fs_tools.write_file(filepath, content))

    def list_files(
        self, directory: str, extension: Optional[str] = None
    ) -> Dict[str, Any]:
        """List files, wrapped in the server's ``{success, files, count}`` shape."""
        import filesystem_mcp_server

        return filesystem_mcp_server._list_files_impl(directory, extension)

    def search_in_file(self, filepath: str, keyword: str) -> Dict[str, Any]:
        """Keyword search via ``fs_tools.search_in_file``."""
        return dict(fs_tools.search_in_file(filepath, keyword))

    def watch_directory(
        self,
        directory: str = ".",
        extension: Optional[str] = None,
        watch_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Create/poll a watch cursor via the server's ``_watch_directory_impl``."""
        import filesystem_mcp_server

        return filesystem_mcp_server._watch_directory_impl(
            directory, watch_id=watch_id, extension=extension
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
        """Concurrent multi-file processing via ``_batch_process_impl``."""
        import filesystem_mcp_server

        return filesystem_mcp_server._batch_process_impl(
            filepaths=filepaths,
            directory=directory,
            extension=extension,
            operation=operation,
            keyword=keyword,
            max_workers=max_workers,
        )


# --- Result parsing ----------------------------------------------------------------


def _parse_tool_result(result: Any) -> Dict[str, Any]:
    """Convert a ``CallToolResult`` into the tool's structured dict.

    Preference order: protocol-level errors become ``{"success": False}``
    dicts; ``structuredContent`` is used when present (unwrapping the
    ``{"result": ...}`` envelope mcp 1.x applies to non-object returns);
    otherwise the first text content block is parsed as JSON.

    Args:
        result: An ``mcp.types.CallToolResult`` (or a duck-typed stand-in).

    Returns:
        The structured payload dict produced by the server-side tool.
    """
    if getattr(result, "isError", False):
        text = _first_text(result) or "tool call failed (no error detail)"
        return {"success": False, "error": text}

    structured = getattr(result, "structuredContent", None)
    if isinstance(structured, dict):
        if "success" in structured:
            return structured
        if set(structured) == {"result"} and isinstance(
            structured["result"], dict
        ):
            return structured["result"]

    text = _first_text(result)
    if text is None:
        return {"success": False, "error": "tool returned no parseable content"}
    try:
        return json.loads(text)
    except (json.JSONDecodeError, TypeError) as exc:
        return {"success": False, "error": f"unparseable tool result: {exc}"}


def _first_text(result: Any) -> Optional[str]:
    """Return the text of the first text content block, if any."""
    for block in getattr(result, "content", None) or []:
        text = getattr(block, "text", None)
        if text is not None:
            return text
    return None


# --- Background-loop plumbing --------------------------------------------------------


class _SessionThread:
    """Daemon thread hosting one event loop and one live MCP session.

    A single long-lived coroutine opens the transport and session context
    managers, signals readiness, then parks on a shutdown event — so the
    anyio cancel scopes enter and exit in the SAME task (required on
    Windows; splitting open/close across tasks corrupts cancel scopes).
    """

    def __init__(self, connect: Any, timeout: float) -> None:
        """Start the thread and wait for the session to become ready.

        Args:
            connect: Zero-arg callable returning the async context manager
                that yields ``(read_stream, write_stream, *rest)``.
            timeout: Seconds to wait for a live, initialized session.

        Raises:
            ConnectionError: If the session is not ready within *timeout*
                or the connection attempt failed outright.
        """
        self._connect = connect
        self._loop = asyncio.new_event_loop()
        self._ready = threading.Event()
        self._shutdown: Optional[asyncio.Event] = None
        self._closed = False
        self.session: Any = None
        self.error: Optional[BaseException] = None

        self._thread = threading.Thread(
            target=self._run, name="mcp-client-session", daemon=True
        )
        self._thread.start()

        ready_in_time = self._ready.wait(timeout)
        if not ready_in_time or self.error is not None or self.session is None:
            error = self.error
            self.close()
            raise ConnectionError(
                f"could not establish MCP session within {timeout:.0f}s "
                f"— {CONNECT_HINT}"
            ) from error

    def _run(self) -> None:
        asyncio.set_event_loop(self._loop)
        try:
            self._loop.run_until_complete(self._main())
        finally:
            self._loop.close()

    async def _main(self) -> None:
        """Open transport + session, signal ready, park until shutdown."""
        from mcp import ClientSession

        self._shutdown = asyncio.Event()
        try:
            async with self._connect() as streams:
                read_stream, write_stream = streams[0], streams[1]
                async with ClientSession(read_stream, write_stream) as session:
                    await session.initialize()
                    self.session = session
                    self._ready.set()
                    await self._shutdown.wait()
                self.session = None
        except BaseException as exc:  # noqa: BLE001 - reported to constructor
            self.error = exc
        finally:
            self._ready.set()

    def submit(self, coro: Any, timeout: float) -> Any:
        """Run *coro* on the session loop and return its result.

        Args:
            coro: Awaitable to execute on the background loop.
            timeout: Seconds to wait for completion.

        Raises:
            RuntimeError: If the session is closed or was never established.
        """
        if self._closed or self.session is None:
            coro.close()
            raise RuntimeError("MCP session is closed")
        future = asyncio.run_coroutine_threadsafe(coro, self._loop)
        return future.result(timeout)

    def close(self) -> None:
        """Signal shutdown and join the thread. Safe to call repeatedly."""
        if self._closed:
            return
        self._closed = True
        if self._thread.is_alive() and self._shutdown is not None:
            try:
                self._loop.call_soon_threadsafe(self._shutdown.set)
            except RuntimeError:
                pass  # loop already closed
        self._thread.join(THREAD_JOIN_TIMEOUT)


# --- McpFileStore --------------------------------------------------------------------


class McpFileStore:
    """:class:`FileStore` backed by a live filesystem MCP server over HTTP.

    Connects eagerly in the constructor so misconfiguration fails fast
    with an actionable message. Usable as a context manager.

    Args:
        url: Streamable HTTP endpoint of the server (``/mcp`` path).
        timeout: Seconds allowed for connection and for each tool call.

    Raises:
        ConnectionError: If no MCP session can be established at *url*.
    """

    def __init__(
        self, url: str = DEFAULT_MCP_URL, timeout: float = DEFAULT_TIMEOUT
    ) -> None:
        self._url = url
        self._timeout = timeout

        def connect() -> Any:
            from mcp.client.streamable_http import streamablehttp_client

            return streamablehttp_client(url)

        try:
            self._session_thread = _SessionThread(connect, timeout)
        except ConnectionError as exc:
            raise ConnectionError(
                f"cannot connect to MCP server at {url} — {CONNECT_HINT}"
            ) from exc

    # -- lifecycle -------------------------------------------------------------

    def close(self) -> None:
        """Shut down the session and background thread (idempotent)."""
        self._session_thread.close()

    def __enter__(self) -> "McpFileStore":
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.close()

    def ping(self) -> bool:
        """Return True if the server answers an MCP ping."""
        try:
            session = self._session_thread.session
            self._session_thread.submit(session.send_ping(), self._timeout)
            return True
        except Exception:  # noqa: BLE001 - liveness probe must not raise
            return False

    # -- tool dispatch -----------------------------------------------------------

    def _call(self, name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Invoke tool *name* with non-None *arguments* and parse the result."""
        payload = {k: v for k, v in arguments.items() if v is not None}
        session = self._session_thread.session
        result = self._session_thread.submit(
            session.call_tool(name, payload), self._timeout
        )
        return _parse_tool_result(result)

    # -- FileStore methods ---------------------------------------------------------

    def read_file(self, filepath: str) -> Dict[str, Any]:
        """Read a file via the server's ``read_file`` tool."""
        return self._call("read_file", {"filepath": filepath})

    def write_file(self, filepath: str, content: str) -> Dict[str, Any]:
        """Write text via the server's ``write_file`` tool."""
        return self._call("write_file", {"filepath": filepath, "content": content})

    def list_files(
        self, directory: str, extension: Optional[str] = None
    ) -> Dict[str, Any]:
        """List files via the server's ``list_files`` tool."""
        return self._call(
            "list_files", {"directory": directory, "extension": extension}
        )

    def search_in_file(self, filepath: str, keyword: str) -> Dict[str, Any]:
        """Search a file via the server's ``search_in_file`` tool."""
        return self._call(
            "search_in_file", {"filepath": filepath, "keyword": keyword}
        )

    def watch_directory(
        self,
        directory: str = ".",
        extension: Optional[str] = None,
        watch_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Create/poll a watch via the server's ``watch_directory`` tool."""
        return self._call(
            "watch_directory",
            {
                "directory": directory,
                "extension": extension,
                "watch_id": watch_id,
            },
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
        """Run a batch via the server's ``batch_process`` tool."""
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

    # -- discovery (MCP dashboard) ---------------------------------------------

    def list_tools(self) -> List[Dict[str, Any]]:
        """Return the server's tools as ``[{name, description, input_schema}]``.

        Returns ``[]`` on any failure — the dashboard renders an empty
        explorer instead of crashing.
        """
        try:
            session = self._session_thread.session
            result = self._session_thread.submit(
                session.list_tools(), self._timeout
            )
            return [
                {
                    "name": tool.name,
                    "description": tool.description or "",
                    "input_schema": tool.inputSchema or {},
                }
                for tool in result.tools
            ]
        except Exception:  # noqa: BLE001 - structured degradation for the UI
            return []

    def list_resources(self) -> List[Dict[str, Any]]:
        """Return the server's resources as ``[{uri, name, description}]``.

        Returns ``[]`` on any failure.
        """
        try:
            session = self._session_thread.session
            result = self._session_thread.submit(
                session.list_resources(), self._timeout
            )
            return [
                {
                    "uri": str(res.uri),
                    "name": res.name or "",
                    "description": res.description or "",
                }
                for res in result.resources
            ]
        except Exception:  # noqa: BLE001 - structured degradation for the UI
            return []

    def read_resource(self, uri: str) -> Dict[str, Any]:
        """Read one resource by URI via ``resources/read``; never raises."""
        from pydantic import AnyUrl

        try:
            session = self._session_thread.session
            result = self._session_thread.submit(
                session.read_resource(AnyUrl(uri)), self._timeout
            )
            texts = [
                block.text
                for block in result.contents
                if getattr(block, "text", None) is not None
            ]
            if not texts:
                return {
                    "success": False,
                    "error": f"resource {uri} returned no text content",
                }
            return {"success": True, "uri": uri, "content": "\n".join(texts)}
        except Exception as exc:  # noqa: BLE001 - structured degradation
            return {"success": False, "error": f"could not read {uri}: {exc}"}


# --- McpWebSearch --------------------------------------------------------------------


class McpWebSearch:
    """DuckDuckGo web search over a stdio MCP server, with graceful failure.

    Connection is lazy: constructing this class never spawns a process or
    raises, so it is always safe to instantiate. After construction,
    :meth:`search` returns ``""`` on ANY failure (missing package, dead
    subprocess, network trouble, timeout) instead of raising.

    Args:
        command: Full command line for the stdio server. Defaults to
            ``[sys.executable, "-m", "duckduckgo_mcp_server.server"]``.
        timeout: Seconds allowed for connection and for each search call.
    """

    def __init__(
        self,
        command: Optional[Sequence[str]] = None,
        timeout: float = DEFAULT_TIMEOUT,
    ) -> None:
        self._command: List[str] = list(
            command or [sys.executable, "-m", DDG_SERVER_MODULE]
        )
        self._timeout = timeout
        self._session_thread: Optional[_SessionThread] = None
        self._failed = False
        self._lock = threading.Lock()

    def _ensure_connected(self) -> Optional[_SessionThread]:
        """Connect on first use; remember permanent failure thereafter."""
        with self._lock:
            if self._failed:
                return None
            if self._session_thread is not None:
                return self._session_thread

            def connect() -> Any:
                from mcp import StdioServerParameters
                from mcp.client.stdio import stdio_client

                params = StdioServerParameters(
                    command=self._command[0], args=self._command[1:]
                )
                return stdio_client(params)

            try:
                self._session_thread = _SessionThread(connect, self._timeout)
                return self._session_thread
            except Exception:  # noqa: BLE001 - degrade, never raise
                self._failed = True
                return None

    def search(self, query: str, max_results: int = 5) -> str:
        """Search DuckDuckGo and return concatenated result text.

        Args:
            query: Search query string.
            max_results: Maximum number of results to request.

        Returns:
            Concatenated text of all returned content blocks, or ``""``
            on any error (graceful degradation — never raises).
        """
        thread = self._ensure_connected()
        if thread is None:
            return ""
        try:
            result = thread.submit(
                thread.session.call_tool(
                    DDG_SEARCH_TOOL,
                    {"query": query, "max_results": max_results},
                ),
                self._timeout,
            )
            if getattr(result, "isError", False):
                return ""
            texts = [
                block.text
                for block in getattr(result, "content", None) or []
                if getattr(block, "text", None)
            ]
            return "\n".join(texts)
        except Exception:  # noqa: BLE001 - degrade, never raise
            return ""

    def close(self) -> None:
        """Shut down the stdio session, if any (idempotent)."""
        with self._lock:
            if self._session_thread is not None:
                self._session_thread.close()
                self._session_thread = None
            self._failed = True
