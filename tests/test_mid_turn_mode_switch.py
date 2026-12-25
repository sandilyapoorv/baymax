"""Tests for mid-turn Shift+Tab permission mode cycling."""

from __future__ import annotations

import asyncio
import io
from pathlib import Path
from typing import Any

from rich.console import Console

from local_ai.app import BaymaxTerminalApp, parse_mid_turn_mode_keys
from local_ai.memory import BaymaxMemoryStore
from local_ai.permissions import PermissionMode


def test_parse_mid_turn_mode_keys_handles_standard_modified_and_split_sequences() -> None:
    buf = bytearray()
    assert parse_mid_turn_mode_keys(b"\x1b[Z", buf) == 1
    assert parse_mid_turn_mode_keys(b"\x1b[1;2Z", buf) == 1
    # Split across two reads
    assert parse_mid_turn_mode_keys(b"\x1b[", buf) == 0
    assert parse_mid_turn_mode_keys(b"Z", buf) == 1
    # Noise mixed with multiple presses
    assert parse_mid_turn_mode_keys(b"abc\x1b[Zx\x1b[A\x1b[Z", buf) == 2
    # Unrelated arrow key ignored cleanly
    assert parse_mid_turn_mode_keys(b"\x1b[B", buf) == 0
    assert len(buf) == 0


def test_mid_turn_shift_tab_switches_mode_live_and_auto_allows_next_tool(tmp_path: Path) -> None:
    mem = BaymaxMemoryStore(state_root=tmp_path / ".baymax")

    async def _run() -> None:
        buf = io.StringIO()
        app = BaymaxTerminalApp(
            base_url="http://127.0.0.1:19999",
            cwd=tmp_path,
            console=Console(file=buf, force_terminal=False, width=100),
            memory_store=mem,
            mode=PermissionMode.AUTO_READ,
        )
        # In AUTO_READ, write_file asks.
        assert app.policy.check("write_file", {"path": "a.py"}) == "ask"
        # Simulate pressing Shift+Tab mid-turn -> flips immediately to AUTO_EDIT.
        new_mode = app._cycle_mode_live()
        assert new_mode == PermissionMode.AUTO_EDIT
        assert app.policy.check("write_file", {"path": "a.py"}) == "allow"
        assert "permission mode -> auto-edit" in buf.getvalue()

        # Simulate pressing Shift+Tab during an active approval prompt for run_command.
        class _FakeSession:
            def __init__(self, owner: BaymaxTerminalApp) -> None:
                self.owner = owner

            async def prompt_async(self, _tokens: Any) -> str:
                # Cycle AUTO_EDIT -> YOLO while waiting on run_command approval.
                self.owner._cycle_mode_live()
                pending = self.owner._pending_approval_ctx
                assert pending is not None
                if self.owner.policy.check(pending[0], pending[1]) == "allow":
                    return "__mode_allow__"
                return "n"

        app._approval_session = _FakeSession(app)  # type: ignore[assignment]
        ok, _why = await app._request_approval("run_command", {"command": "pytest -q"})
        assert ok is True
        assert app.policy.mode == PermissionMode.YOLO
        assert app._pending_approval_ctx is None

    asyncio.run(_run())
