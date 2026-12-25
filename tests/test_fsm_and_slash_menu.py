"""Tests for interactive `/` command menu with descriptions, 6-stage FSM, and `/auto` mode."""

from __future__ import annotations

import asyncio
import io
import json
from pathlib import Path
from typing import Any

from prompt_toolkit.completion import CompleteEvent
from prompt_toolkit.document import Document
from rich.console import Console

from local_ai.app import (
    SLASH_COMMANDS,
    SLASH_COMMAND_SPECS,
    BaymaxTerminalApp,
    SlashCommandCompleter,
)
from local_ai.client import StreamEvent
from local_ai.memory import BaymaxMemoryStore
from local_ai.orchestrator import (
    MilestoneSpec,
    ProjectPlan,
    audit_workspace_files,
    extract_target_dir_from_goal,
    probe_workspace_toolchain,
    verify_expected_artifacts,
)
from local_ai.permissions import PermissionMode


def test_slash_completer_shows_all_commands_with_descriptions() -> None:
    comp = SlashCommandCompleter(SLASH_COMMAND_SPECS)
    ev = CompleteEvent()

    all_hits = list(comp.get_completions(Document("/"), ev))
    assert len(all_hits) == len(SLASH_COMMANDS)
    assert all(str(c.display_meta_text).strip() for c in all_hits)
    names = [c.text for c in all_hits]
    assert "/auto" in names and "/build" in names and "/resume-build" in names
    assert "/web" not in names

    # Filtering prioritizes prefix matches, then substring matches.
    b_hits = [c.text for c in comp.get_completions(Document("/b"), ev)]
    assert b_hits[:3] == ["/build", "/btw", "/bad"]
    assert "/resume-build" in b_hits

    # Normal text or command args stay clean (no dropdown).
    assert list(comp.get_completions(Document("hello world"), ev)) == []
    assert list(comp.get_completions(Document("/auto build app"), ev)) == []


def test_bare_slash_prints_descriptions_table(tmp_path: Path) -> None:
    mem = BaymaxMemoryStore(state_root=tmp_path / ".baymax")

    async def _run() -> None:
        buf = io.StringIO()
        app = BaymaxTerminalApp(
            base_url="http://127.0.0.1:19999",
            cwd=tmp_path,
            console=Console(file=buf, force_terminal=False, width=120),
            memory_store=mem,
        )
        await app.handle_user_input("/")
        out = buf.getvalue()
        assert "/auto" in out
        assert "6-stage FSM" in out
        assert "/resume-build" in out

    asyncio.run(_run())


def test_probe_toolchain_and_extract_target_dir(tmp_path: Path) -> None:
    proj = tmp_path / "demo_proj"
    proj.mkdir()
    (proj / "pyproject.toml").write_text("[project]\nname='demo'\n", encoding="utf-8")
    snap = probe_workspace_toolchain(proj)
    assert snap["root"] == str(proj.resolve())
    assert "pyproject.toml" in snap["manifests"]
    assert "python3" in snap["tools_found"]
    assert snap["disk_free_gib"] >= 0

    assert extract_target_dir_from_goal("make app in /home/shiv/Downloads/task-manager/ please") == Path(
        "/home/shiv/Downloads/task-manager"
    ).resolve()
    assert extract_target_dir_from_goal("edit /tmp/only_file.py") is None


def test_multilang_calibration_and_artifact_gate(tmp_path: Path) -> None:
    good_kt = tmp_path / "Good.kt"
    good_kt.write_text('fun greet(): String {\n    val s = "not { a mismatch }"\n    return s\n}\n', encoding="utf-8")
    bad_kt = tmp_path / "Bad.kt"
    bad_kt.write_text('fun broken() {\n    TODO("finish later")\n', encoding="utf-8")
    bad_json = tmp_path / "broken.json"
    bad_json.write_text("{bad", encoding="utf-8")

    rep_good = audit_workspace_files(tmp_path, ["Good.kt"])
    assert rep_good.ok is True

    rep_bad = audit_workspace_files(tmp_path, ["Bad.kt", "broken.json"])
    assert rep_bad.ok is False
    assert any("unclosed" in e for e in rep_bad.syntax_errors)
    assert any("invalid JSON" in e for e in rep_bad.syntax_errors)
    assert any("TODO" in s for s in rep_bad.stubs)

    apk = tmp_path / "app" / "build" / "app-debug.apk"
    apk.parent.mkdir(parents=True)
    apk.write_bytes(b"apk-data")
    empty = tmp_path / "empty.bin"
    empty.write_bytes(b"")
    verified, missing = verify_expected_artifacts(tmp_path, ["**/*.apk", "empty.bin", "nope.apk"])
    assert len(verified) == 1 and "app-debug.apk" in verified[0]
    assert missing == ["empty.bin", "nope.apk"]


def test_auto_mode_asks_once_then_runs_six_stage_fsm(tmp_path: Path) -> None:
    mem = BaymaxMemoryStore(state_root=tmp_path / ".baymax")
    target = tmp_path / "hello_app"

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

        step_calls = 0

        async def fake_poll():
            app.status.online = True
            return app.status

        async def fake_stream(*, model, messages, thinking_level, tools, temperature=None, max_tokens=None):
            nonlocal step_calls
            step_calls += 1
            if tools is None:
                # Stage 2 Blueprint Architect JSON response
                blueprint = {
                    "title": "Hello App",
                    "architecture_summary": "Tiny verified Python module.",
                    "required_tools": ["python3"],
                    "expected_artifacts": ["hello.py"],
                    "contracts": {"hello.py": "exports greet()->str"},
                    "milestones": [
                        {
                            "id": "M1",
                            "title": "Write hello.py",
                            "goal": "Implement greet() cleanly.",
                            "files": ["hello.py"],
                            "dependencies": [],
                            "verify_cmd": "python3 -c 'import hello; assert hello.greet()==\"hi\"'",
                        }
                    ],
                }
                yield StreamEvent(kind="content", text=json.dumps(blueprint))
            elif step_calls == 2:
                # Stage 4 Milestone M1 writes hello.py
                yield StreamEvent(
                    kind="tool_calls",
                    tool_calls=[
                        {
                            "id": "w1",
                            "type": "function",
                            "function": {
                                "name": "write_file",
                                "arguments": json.dumps({"path": "hello.py", "content": 'def greet() -> str:\n    return "hi"\n'}),
                            },
                        }
                    ],
                )
            else:
                yield StreamEvent(kind="content", text="Milestone complete.")
            yield StreamEvent(kind="usage", usage={"prompt_tokens": 30, "completion_tokens": 12})

        app.client.fetch_status = fake_poll  # type: ignore[method-assign]
        app.client.stream_chat = fake_stream  # type: ignore[method-assign]

        # Bare /auto asks exactly once for the work.
        await app.handle_user_input("/auto")
        assert app._awaiting_auto_goal is True
        assert "What's the work?" in buf.getvalue()

        # Next plain reply launches the entire 6-stage FSM automatically.
        await app.handle_user_input(f"build hello app in {target}")
        assert app._awaiting_auto_goal is False
        assert app._auto_fsm_active is False
        assert app.policy.autonomous_local is False
        assert (target / "hello.py").is_file()
        assert "COMPLETE" in app.last_answer
        assert "hello.py" in app.last_answer

        # Saved plan.json & env.json exist on disk for /resume-build.
        tasks_dir = mem.root / "tasks"
        plan_files = list(tasks_dir.glob("*/plan.json"))
        assert len(plan_files) == 1
        saved = ProjectPlan.load(plan_files[0])
        assert saved.stage == "done" and saved.env_snapshot.get("tools_found", {}).get("python3")
        assert (plan_files[0].parent / "env.json").is_file()

        # /resume-build runs cleanly on completed plan.
        await app.handle_user_input("/resume-build")
        assert "Build Complete" in buf.getvalue()

    asyncio.run(_run())
