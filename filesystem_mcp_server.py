"""filesystem_mcp_server.py — Milestone 4: MCP filesystem server.

Converts the Milestone 1 file tools (``fs_tools``) into a Model Context
Protocol server using the official MCP Python SDK (``mcp.server.fastmcp``).
The SDK handles JSON-RPC 2.0 framing; this module contributes:

* **Tools** — ``read_file``, ``list_files``, ``write_file``,
  ``search_in_file`` (Milestone 1 parity), plus two server-side extensions:
  ``watch_directory`` (stateful poll cursor reporting new/modified/deleted
  files between calls) and ``batch_process`` (concurrent multi-file
  read/metadata/search via a thread pool).
* **Resources** — ``resume://index`` (JSON metadata of every resume),
  ``resume://{filename}`` (template serving extracted text of any resume),
  and one concrete resource per file found in ``resumes/`` at startup so
  ``resources/list`` enumerates the corpus for discovery.
* **Config management** — precedence CLI args (``--base-dir``, ``--host``,
  ``--port``) > env (``FS_TOOLS_BASE_DIR``, ``MCP_FS_HOST``, ``MCP_FS_PORT``)
  > defaults (cwd, 127.0.0.1, 8765).
* **Health endpoint** — ``GET /health`` for liveness checks.

Run:

    python filesystem_mcp_server.py [--base-dir DIR] [--host HOST] [--port N]

The MCP endpoint (streamable HTTP transport) is served at ``/mcp``.

Design notes
------------
All logic lives in plain ``_impl`` functions that are unit-testable without
any MCP machinery; the ``@mcp.tool()`` wrappers are thin adapters. Domain
failures are returned as structured ``{"success": False, "error": ...}``
dicts (matching the fs_tools convention) rather than raised, so an LLM
client always receives an inspectable payload.
"""

from __future__ import annotations

import argparse
import json
import os
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.resources import FunctionResource
from pydantic import AnyUrl

import fs_tools

# --- Constants -----------------------------------------------------------------

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8765
RESUMES_DIR = "resumes"
MAX_BATCH_CONTENT_CHARS = 4000
BATCH_OPERATIONS = ("read", "metadata", "search")
SERVER_NAME = "resume-filesystem"
SERVER_INSTRUCTIONS = (
    "Sandboxed filesystem server for resume files. Tools mirror the "
    "fs_tools API and return structured {'success': ...} dicts; resources "
    "expose the resumes/ corpus under the resume:// scheme."
)

# --- Config --------------------------------------------------------------------


@dataclass(frozen=True)
class ServerConfig:
    """Resolved server configuration (immutable)."""

    base_dir: str
    host: str
    port: int


def resolve_config(argv: Optional[Sequence[str]] = None) -> ServerConfig:
    """Resolve config with precedence CLI > environment > defaults.

    Args:
        argv: CLI argument list (``None`` means ``sys.argv[1:]``).

    Returns:
        A frozen :class:`ServerConfig`.
    """
    parser = argparse.ArgumentParser(
        prog="filesystem_mcp_server",
        description="MCP filesystem server for resume files (Milestone 4).",
    )
    parser.add_argument("--base-dir", help="Sandbox root (sets FS_TOOLS_BASE_DIR)")
    parser.add_argument("--host", help=f"Bind host (default {DEFAULT_HOST})")
    parser.add_argument("--port", type=int, help=f"Bind port (default {DEFAULT_PORT})")
    args = parser.parse_args(argv)

    base_dir = args.base_dir or os.environ.get("FS_TOOLS_BASE_DIR") or os.getcwd()
    host = args.host or os.environ.get("MCP_FS_HOST") or DEFAULT_HOST

    if args.port is not None:
        port = args.port
    else:
        raw_port = os.environ.get("MCP_FS_PORT", "")
        try:
            port = int(raw_port) if raw_port else DEFAULT_PORT
        except ValueError:
            raise SystemExit(f"MCP_FS_PORT is not a valid integer: {raw_port!r}")

    return ServerConfig(base_dir=str(base_dir), host=host, port=port)


# --- Shared helpers --------------------------------------------------------------


def _error(message: str) -> Dict[str, Any]:
    return {"success": False, "error": message}


def _sandbox_root() -> Path:
    return Path(os.environ.get("FS_TOOLS_BASE_DIR", os.getcwd())).resolve()


def _resolve_dir(directory: str) -> Path:
    """Resolve *directory* inside the sandbox, mirroring fs_tools' rules.

    Raises:
        ValueError: If the path is empty, escapes the sandbox, or is not an
            existing directory.
    """
    if not directory or not str(directory).strip():
        raise ValueError("directory must not be empty")
    base = _sandbox_root()
    raw = Path(str(directory))
    candidate = (raw if raw.is_absolute() else base / raw).resolve()
    try:
        candidate.relative_to(base)
    except ValueError:
        raise ValueError(f"path escapes the allowed base directory: {directory}")
    if not candidate.is_dir():
        raise ValueError(f"not an existing directory: {directory}")
    return candidate


# --- Core tool impls (Milestone 1 parity) -----------------------------------------


def _read_file_impl(filepath: str) -> Dict[str, Any]:
    """Read a resume file (.txt/.pdf/.docx) and return text + metadata."""
    return dict(fs_tools.read_file(filepath))


def _list_files_impl(
    directory: str, extension: Optional[str] = None
) -> Dict[str, Any]:
    """List files in a directory, wrapped in a structured envelope.

    ``fs_tools.list_files`` returns a bare list (empty on error) to satisfy
    the Milestone 1 signature; MCP clients get a richer envelope here, with
    an explicit error when the directory itself is invalid.
    """
    try:
        _resolve_dir(directory)
    except ValueError as exc:
        return _error(str(exc))
    files = fs_tools.list_files(directory, extension)
    return {"success": True, "files": files, "count": len(files)}


def _write_file_impl(filepath: str, content: str) -> Dict[str, Any]:
    """Write UTF-8 text to a sandboxed path, creating parents as needed."""
    return dict(fs_tools.write_file(filepath, content))


def _search_in_file_impl(filepath: str, keyword: str) -> Dict[str, Any]:
    """Case-insensitive keyword search with context snippets."""
    return dict(fs_tools.search_in_file(filepath, keyword))


# --- watch_directory ----------------------------------------------------------------

# Poll-cursor registry: watch_id -> {directory, extension, snapshot}.
# snapshot maps file name -> (modified iso string, size).
_WATCHES: Dict[str, Dict[str, Any]] = {}
_WATCHES_LOCK = threading.Lock()


def _dir_snapshot(directory: str, extension: Optional[str]) -> Dict[str, tuple]:
    files = fs_tools.list_files(directory, extension)
    return {f["name"]: (f["modified"], f["size"]) for f in files}


def _watch_directory_impl(
    directory: str,
    watch_id: Optional[str] = None,
    extension: Optional[str] = None,
) -> Dict[str, Any]:
    """Create or poll a directory watch (stateful poll cursor).

    First call (no ``watch_id``): snapshots the directory and reports every
    current file as ``new``. Subsequent calls with the returned ``watch_id``
    diff the live listing against the stored snapshot, report
    new/modified/deleted file names, and advance the snapshot.
    """
    checked_at = datetime.now().isoformat()

    if watch_id is None:
        try:
            _resolve_dir(directory)
        except ValueError as exc:
            return _error(str(exc))
        snapshot = _dir_snapshot(directory, extension)
        new_id = str(uuid.uuid4())
        with _WATCHES_LOCK:
            _WATCHES[new_id] = {
                "directory": directory,
                "extension": extension,
                "snapshot": snapshot,
            }
        return {
            "success": True,
            "watch_id": new_id,
            "directory": directory,
            "new": sorted(snapshot),
            "modified": [],
            "deleted": [],
            "checked_at": checked_at,
        }

    with _WATCHES_LOCK:
        watch = _WATCHES.get(watch_id)
        if watch is None:
            return _error(f"unknown watch_id: {watch_id}")
        previous = watch["snapshot"]
        watch_dir = watch["directory"]
        watch_ext = watch["extension"]

    current = _dir_snapshot(watch_dir, watch_ext)
    new = sorted(name for name in current if name not in previous)
    modified = sorted(
        name
        for name, sig in current.items()
        if name in previous and previous[name] != sig
    )
    deleted = sorted(name for name in previous if name not in current)

    with _WATCHES_LOCK:
        if watch_id in _WATCHES:  # re-check: may have been dropped concurrently
            _WATCHES[watch_id] = {
                "directory": watch_dir,
                "extension": watch_ext,
                "snapshot": current,
            }

    return {
        "success": True,
        "watch_id": watch_id,
        "directory": watch_dir,
        "new": new,
        "modified": modified,
        "deleted": deleted,
        "checked_at": checked_at,
    }


# --- batch_process --------------------------------------------------------------------


def _truncated_read(filepath: str) -> Dict[str, Any]:
    """read_file with content capped at MAX_BATCH_CONTENT_CHARS."""
    result = _read_file_impl(filepath)
    content = result.get("content")
    if result.get("success") and content and len(content) > MAX_BATCH_CONTENT_CHARS:
        return {
            **result,
            "content": content[:MAX_BATCH_CONTENT_CHARS],
            "truncated": True,
        }
    return result


def _metadata_read(filepath: str) -> Dict[str, Any]:
    """read_file result with the content payload stripped."""
    result = _read_file_impl(filepath)
    return {k: v for k, v in result.items() if k != "content"}


def _batch_targets(
    filepaths: Optional[List[str]],
    directory: Optional[str],
    extension: Optional[str],
) -> List[str]:
    """Resolve the file set for a batch run (raises ValueError on bad combos)."""
    if filepaths:
        return list(filepaths)
    if directory:
        listing = _list_files_impl(directory, extension)
        if not listing["success"]:
            raise ValueError(listing["error"])
        paths = [f["path"] for f in listing["files"]]
        if not paths:
            raise ValueError(f"no matching files in directory: {directory}")
        return paths
    raise ValueError("provide either 'filepaths' or 'directory'")


def _batch_process_impl(
    filepaths: Optional[List[str]] = None,
    directory: Optional[str] = None,
    extension: Optional[str] = None,
    operation: str = "read",
    keyword: Optional[str] = None,
    max_workers: int = 4,
) -> Dict[str, Any]:
    """Process many files concurrently with a thread pool.

    Operations: ``read`` (content truncated to keep payloads sane),
    ``metadata`` (read minus content), ``search`` (requires ``keyword``).
    Per-file failures are recorded in ``results`` without failing the batch.
    """
    if operation not in BATCH_OPERATIONS:
        return _error(
            f"unknown operation '{operation}'; supported: {', '.join(BATCH_OPERATIONS)}"
        )
    if operation == "search" and (not keyword or not keyword.strip()):
        return _error("operation 'search' requires a non-empty keyword")

    try:
        targets = _batch_targets(filepaths, directory, extension)
    except ValueError as exc:
        return _error(str(exc))

    if operation == "read":
        worker = _truncated_read
    elif operation == "metadata":
        worker = _metadata_read
    else:
        def worker(path: str) -> Dict[str, Any]:
            return _search_in_file_impl(path, keyword)

    def safe_worker(path: str) -> Dict[str, Any]:
        try:
            return worker(path)
        except Exception as exc:  # noqa: BLE001 - batch must never explode
            return _error(f"unexpected error processing {path}: {exc}")

    workers = max(1, int(max_workers))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        outcomes = list(pool.map(safe_worker, targets))

    results = dict(zip(targets, outcomes))
    processed = sum(1 for r in results.values() if r.get("success"))
    return {
        "success": True,
        "operation": operation,
        "processed": processed,
        "failed": len(results) - processed,
        "results": results,
    }


# --- Resource helpers -------------------------------------------------------------


def _resume_index() -> List[Dict[str, Any]]:
    """Metadata for every file in resumes/ (name, size, modified, extension)."""
    return [
        {
            "name": f["name"],
            "size": f["size"],
            "modified": f["modified"],
            "extension": f["extension"],
        }
        for f in fs_tools.list_files(RESUMES_DIR)
    ]


def _resume_text(filename: str) -> str:
    """Extracted text of resumes/<filename>; raises ValueError on failure."""
    result = fs_tools.read_file(f"{RESUMES_DIR}/{filename}")
    if not result.get("success"):
        raise ValueError(f"cannot read resume '{filename}': {result.get('error')}")
    return result["content"]


# --- Server factory ------------------------------------------------------------------


def _register_tools(server: FastMCP) -> None:
    """Attach the six MCP tools as thin wrappers over the _impl functions."""

    @server.tool()
    def read_file(filepath: str) -> Dict[str, Any]:
        """Read a resume file (.txt, .pdf or .docx) and extract its text.

        Returns {success, filepath, content, metadata} on success, where
        metadata holds size, modified (ISO 8601), extension and a
        format-dependent unit/count. On failure: {success: false, error}.
        """
        return _read_file_impl(filepath)

    @server.tool()
    def list_files(directory: str, extension: Optional[str] = None) -> Dict[str, Any]:
        """List files in a sandboxed directory, optionally filtered by extension.

        Extension may be given with or without the leading dot. Returns
        {success, files: [{name, path, size, modified, extension}], count}.
        """
        return _list_files_impl(directory, extension)

    @server.tool()
    def write_file(filepath: str, content: str) -> Dict[str, Any]:
        """Write UTF-8 text to a file inside the sandbox.

        Parent directories are created as needed. Returns
        {success, filepath, bytes_written} or {success: false, error}.
        """
        return _write_file_impl(filepath, content)

    @server.tool()
    def search_in_file(filepath: str, keyword: str) -> Dict[str, Any]:
        """Case-insensitively search a file for a keyword with context snippets.

        Returns {success, filepath, keyword, match_count, matches} where each
        match has char_start, char_end, snippet and (for .txt/.docx) a
        line_number.
        """
        return _search_in_file_impl(filepath, keyword)

    @server.tool()
    def watch_directory(
        directory: str,
        watch_id: Optional[str] = None,
        extension: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Watch a directory for changes using a stateful poll cursor.

        Call without watch_id to start a watch: the response contains a
        watch_id and lists every current file as 'new'. Poll again with that
        watch_id to receive only the files that were added, modified or
        deleted since the previous call.
        """
        return _watch_directory_impl(directory, watch_id, extension)

    @server.tool()
    def batch_process(
        filepaths: Optional[List[str]] = None,
        directory: Optional[str] = None,
        extension: Optional[str] = None,
        operation: str = "read",
        keyword: Optional[str] = None,
        max_workers: int = 4,
    ) -> Dict[str, Any]:
        """Process many files concurrently (thread pool).

        Target files come from explicit 'filepaths' or from
        'directory' (+ optional 'extension'). Operations: 'read' (content
        truncated to 4000 chars), 'metadata' (no content), 'search'
        (requires 'keyword'). Per-file failures are reported in 'results'
        while the batch itself still succeeds.
        """
        return _batch_process_impl(
            filepaths, directory, extension, operation, keyword, max_workers
        )


def _register_resources(server: FastMCP) -> None:
    """Attach the resume:// resources (index, template, per-file concrete)."""

    @server.resource(
        "resume://index",
        name="resume-index",
        description="JSON metadata (name/size/modified/extension) for every resume.",
        mime_type="application/json",
    )
    def resume_index() -> str:
        return json.dumps(_resume_index(), indent=2)

    @server.resource(
        "resume://{filename}",
        name="resume-file",
        description="Extracted plain text of resumes/<filename>.",
        mime_type="text/plain",
    )
    def resume_file(filename: str) -> str:
        return _resume_text(filename)

    # Concrete resources for discovery: resources/list only enumerates
    # registered resources (templates are listed separately), so register one
    # per file that exists at startup.
    for info in fs_tools.list_files(RESUMES_DIR):
        name = info["name"]

        def _make_reader(fname: str):
            def _read() -> str:
                return _resume_text(fname)

            return _read

        server.add_resource(
            FunctionResource(
                uri=AnyUrl(f"resume://{name}"),
                name=name,
                description=f"Extracted text of resumes/{name}",
                mime_type="text/plain",
                fn=_make_reader(name),
            )
        )


def _register_routes(server: FastMCP) -> None:
    """Attach plain HTTP routes (health check) alongside the MCP endpoint."""
    from starlette.requests import Request
    from starlette.responses import JSONResponse

    @server.custom_route("/health", methods=["GET"])
    async def health(_request: Request) -> JSONResponse:
        return JSONResponse(
            {
                "status": "ok",
                "base_dir": str(_sandbox_root()),
                "resumes_indexed": len(fs_tools.list_files(RESUMES_DIR)),
            }
        )


def create_server(
    base_dir: Optional[str] = None,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
) -> FastMCP:
    """Build a fully-registered FastMCP instance.

    Args:
        base_dir: If given, exported as ``FS_TOOLS_BASE_DIR`` *before* any
            fs_tools call so all tools and resources are sandboxed to it.
        host: Bind host for the HTTP transport.
        port: Bind port for the HTTP transport.
    """
    if base_dir:
        os.environ["FS_TOOLS_BASE_DIR"] = str(base_dir)

    server = FastMCP(
        SERVER_NAME,
        instructions=SERVER_INSTRUCTIONS,
        host=host,
        port=port,
    )
    _register_tools(server)
    _register_resources(server)
    _register_routes(server)
    return server


def main(argv: Optional[Sequence[str]] = None) -> None:
    """CLI entry point: resolve config, build the server, serve over HTTP."""
    config = resolve_config(argv)
    server = create_server(
        base_dir=config.base_dir, host=config.host, port=config.port
    )
    print(
        f"[{SERVER_NAME}] serving http://{config.host}:{config.port}/mcp "
        f"(base_dir={config.base_dir})"
    )
    server.run(transport="streamable-http")


# Module-level instance for `mcp dev` / imports; production runs go through
# main(), which builds a fresh instance from the resolved config.
mcp = create_server()


if __name__ == "__main__":
    main()
