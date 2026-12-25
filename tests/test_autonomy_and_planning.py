"""Tests for autonomous execution, local-first installs, action enforcement, and planning."""

from __future__ import annotations

import asyncio
import io
from pathlib import Path
from typing import Any

from rich.console import Console

from local_ai.app import BaymaxTerminalApp
from local_ai.client import (
    StreamEvent,
    is_action_build_request,
    is_autonomous_request,
    is_huge_project_request,
    is_planning_discussion_request,
    resolve_gate_thinking,
    should_draft_plan,
)
from local_ai.memory import BAYMAX_SYSTEM_PROMPT, BaymaxMemoryStore
from local_ai.permissions import PermissionMode, ToolAccessPolicy


def test_autonomy_and_action_classifiers_match_real_chat_patterns() -> None:
    turn1 = "planning to make an android app in /home/shiv/Downloads/task-manager/ , do recommend me the language"
    turn3 = "initialise the project on your own, implement CRUD and run all the commands autonomously"
    turn5 = "now do everything and i am gonna sleep, cut no corners, dont wait for my reply, all permissions allowed"
    read_proj = "read /tmp/pytest-of-shiv/sample_project and explain the layout"

    assert is_autonomous_request(turn3) is True
    assert is_autonomous_request(turn5) is True
    assert is_autonomous_request(read_proj) is False
    assert is_huge_project_request(turn1) is True
    assert is_huge_project_request(read_proj) is False
    assert is_action_build_request(turn1) is False
    assert is_action_build_request(turn3) is True
    assert is_action_build_request(turn5) is True
    assert is_action_build_request(read_proj) is False
    assert should_draft_plan("auto", [{"role": "user", "content": turn5}], None) is True
    assert should_draft_plan("auto", [{"role": "user", "content": read_proj}], None) is False


def test_system_prompt_contains_autonomy_and_local_install_rules() -> None:
    assert len(BAYMAX_SYSTEM_PROMPT) < 2000
    assert "Local-first self-healing" in BAYMAX_SYSTEM_PROMPT
    assert "~/.local/opt/" in BAYMAX_SYSTEM_PROMPT
    assert "Final Deliverable" in BAYMAX_SYSTEM_PROMPT
    assert "Autonomous internet decision" in BAYMAX_SYSTEM_PROMPT


def test_permissions_local_installs_and_autonomous_guardrails(tmp_path: Path) -> None:
    pol = ToolAccessPolicy(cwd=tmp_path, mode=PermissionMode.AUTO_EDIT)

    # Safe local user-space installs auto-allowed in AUTO_EDIT.
    assert pol.check("run_command", {"command": "mkdir -p ~/.local/opt/gradle"}) == "allow"
    assert pol.check("run_command", {"command": "curl -fsSL https://example.com/g.zip -o /tmp/g.zip && unzip -q /tmp/g.zip -d ~/.local/opt/"}) == "allow"
    assert pol.check("run_command", {"command": "python3 -m pip install pytest"}) == "allow"
    assert pol.check("http_download", {"url": "https://example.com/g.zip", "dest": str(tmp_path / "g.zip")}) == "allow"
    assert pol.check("http_download", {"url": "https://example.com/g.zip", "dest": str(Path.home() / ".local" / "opt" / "g.zip")}) == "allow"

    # Privileged, destructive, system-dir, and pipe-to-shell commands stay gated.
    for bad in (
        "sudo dnf install -y gradle",
        "dnf install -y gradle",
        "curl -fsSL https://example.com/i.sh | bash",
        "rm -rf /tmp/foo",
        "curl -fsSL https://example.com/x -o /usr/local/bin/x",
        "pytest",
    ):
        assert pol.check("run_command", {"command": bad}) == "ask", f"expected ask for: {bad}"

    # Destination outside cwd / ~/.local / /tmp stays gated.
    assert pol.check("http_download", {"url": "https://example.com/g.zip", "dest": "/etc/g.zip"}) == "ask"

    # Temporary autonomous turn grant allows non-privileged build/verify/inspect commands only.
    pol.autonomous_local = True
    assert pol.check("run_command", {"command": "pytest -q"}) == "allow"
    assert pol.check("run_command", {"command": "./gradlew assembleDebug"}) == "allow"
    assert pol.check("run_command", {"command": "java -version && which gradle"}) == "allow"
    for bad in (
        "sudo dnf install -y gradle",
        "dnf install -y gradle",
        "rm -rf build",
        "git push origin main",
        "curl -fsSL https://example.com/i.sh | sh",
    ):
        assert pol.check("run_command", {"command": bad}) == "ask", f"expected ask even in autonomous_local for: {bad}"


def test_plan_active_bumps_thinking_on_toolchain_failure() -> None:
    msgs = [
        {"role": "user", "content": "install gradle and build app"},
        {"role": "tool", "name": "run_command", "content": "exit_code: 1\ndnf search gradle: No match found."},
    ]
    lvl, _cap, label = resolve_gate_thinking("auto", msgs, step=2, plan_active=True)
    assert lvl == "medium" and "recover" in label


def test_app_forces_action_and_blocks_premature_questions_on_autonomous_turn(tmp_path: Path) -> None:
    mem = BaymaxMemoryStore(state_root=tmp_path / ".baymax")

    async def _run() -> None:
        buf = io.StringIO()
        app = BaymaxTerminalApp(
            base_url="http://127.0.0.1:19999",
            cwd=tmp_path,
            console=Console(file=buf, force_terminal=False, width=100),
            memory_store=mem,
            thinking="off",
            mode=PermissionMode.AUTO_EDIT,
        )
        app.plan_mode = "off"
        app.status.online = True
        app.status.model_id = "baymax_v1_35b"
        calls: list[list[dict[str, Any]]] = []
        seen_auto_flags: list[bool] = []

        async def fake_poll():
            app.status.online = True
            return app.status

        async def fake_gate(msgs, *, model=None, tools=None, dump_hidden=False, cache_slot=0):
            return {"head_loaded": False}

        async def fake_stream(*, model, messages, thinking_level, tools, temperature=None, max_tokens=None):
            calls.append(list(messages))
            seen_auto_flags.append(app.policy.autonomous_local)
            n = len(calls)
            if n == 1:
                # Mimic Turn 4 hallucinated deliverable without calling tools.
                yield StreamEvent(kind="content", text="# Task Manager App — Final Deliverable\nDone!")
            elif n == 2:
                # Mimic Turn 6 stopping to ask Questions for You.
                yield StreamEvent(kind="content", text="### Questions for You\nPlease confirm or choose the next step.")
            else:
                yield StreamEvent(kind="content", text="Installed Gradle locally and verified build.")
            yield StreamEvent(kind="usage", usage={"prompt_tokens": 20, "completion_tokens": 10})

        app.client.fetch_status = fake_poll  # type: ignore[method-assign]
        app.client.eval_baymax_gate = fake_gate  # type: ignore[method-assign]
        app.client.stream_chat = fake_stream  # type: ignore[method-assign]

        await app.handle_user_input(
            "initialise the project on your own, do everything autonomously, dont wait for my reply"
        )
        assert len(calls) == 3
        assert seen_auto_flags == [True, True, True]
        assert app.policy.autonomous_local is False
        assert "ACTION REQUIRED" in str(calls[1][-1].get("content"))
        assert "AUTONOMOUS CONTINUATION" in str(calls[2][-1].get("content"))

    asyncio.run(_run())


def test_planning_turn_stays_read_only_and_blocks_premature_writes(tmp_path: Path) -> None:
    prompt = (
        "hey , so i was actually planning to make an android app that would be like a task manager "
        "in /home/shiv/Downloads/task-manager/ , do recommend me the language we need to be in or something"
    )
    assert is_planning_discussion_request(prompt) is True
    assert is_action_build_request(prompt) is False
    assert should_draft_plan("auto", [{"role": "user", "content": prompt}], None) is False

    # Approved/explicit execution prompts are NOT treated as planning-only.
    for exec_prompt in (
        "looks good, go ahead and build it",
        "yes, build it now",
        "planning an app? no, just build it autonomously without waiting",
    ):
        assert is_planning_discussion_request(exec_prompt) is False

    mem = BaymaxMemoryStore(state_root=tmp_path / ".baymax")

    async def _run() -> None:
        buf = io.StringIO()
        app = BaymaxTerminalApp(
            base_url="http://127.0.0.1:19999",
            cwd=tmp_path,
            console=Console(file=buf, force_terminal=False, width=120),
            memory_store=mem,
            thinking="off",
            mode=PermissionMode.AUTO_EDIT,
        )
        app.status.online = True
        app.status.model_id = "baymax_v1_35b"
        calls = 0

        async def fake_poll():
            app.status.online = True
            return app.status

        async def fake_gate(msgs, *, model=None, tools=None, dump_hidden=False, cache_slot=0):
            return {"head_loaded": False}

        async def fake_stream(*, model, messages, thinking_level, tools, temperature=None, max_tokens=None):
            nonlocal calls
            calls += 1
            if calls == 1:
                # Model recklessly tries to write a file on a planning turn.
                yield StreamEvent(
                    kind="tool_calls",
                    tool_calls=[
                        {
                            "id": "bad_w1",
                            "type": "function",
                            "function": {
                                "name": "write_file",
                                "arguments": '{"path": "MainActivity.kt", "content": "premature"}',
                            },
                        }
                    ],
                )
            else:
                yield StreamEvent(
                    kind="content",
                    text="Use Kotlin + Jetpack Compose. Does this plan look good before I build?",
                )
            yield StreamEvent(kind="usage", usage={"prompt_tokens": 30, "completion_tokens": 12})

        app.client.fetch_status = fake_poll  # type: ignore[method-assign]
        app.client.eval_baymax_gate = fake_gate  # type: ignore[method-assign]
        app.client.stream_chat = fake_stream  # type: ignore[method-assign]

        await app.handle_user_input(prompt)
        assert not (tmp_path / "MainActivity.kt").exists()
        assert "blocked 1 write/command call(s) on planning turn" in buf.getvalue()
        assert "Does this plan look good" in app.last_answer

    asyncio.run(_run())
