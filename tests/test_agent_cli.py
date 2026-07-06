"""Tests for agent_cli.build_file_store — MCP-vs-local selection and fallback.

The REPL loop itself is exercised manually (see docs/test_scenarios.md S10/S11);
these tests pin the store-selection branches, which carry the SystemExit
control flow.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent_cli import MCP_START_HINT, build_file_store  # noqa: E402
from mcp_fs_client import LocalFileStore  # noqa: E402

# Nothing listens here: connection is refused immediately, keeping tests fast.
DEAD_URL = "http://127.0.0.1:1/mcp"


def test_local_fs_flag_skips_mcp():
    store, line = build_file_store(DEAD_URL, local_fs=True, require_mcp=False)
    assert isinstance(store, LocalFileStore)
    assert "--local-fs" in line


def test_unreachable_server_falls_back_with_warning(capsys):
    store, line = build_file_store(DEAD_URL, local_fs=False, require_mcp=False)
    assert isinstance(store, LocalFileStore)
    assert "fallback" in line
    assert "unreachable" in capsys.readouterr().out


def test_require_mcp_exits_with_hint():
    with pytest.raises(SystemExit) as excinfo:
        build_file_store(DEAD_URL, local_fs=False, require_mcp=True)
    assert MCP_START_HINT in str(excinfo.value)
