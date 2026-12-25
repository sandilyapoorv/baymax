"""Tests for calibrated on-demand domain playbooks (`skills/*.md`)."""

from __future__ import annotations

import asyncio
import io
import json
from pathlib import Path
from typing import Any

from rich.console import Console

from local_ai.app import SLASH_COMMANDS, BaymaxTerminalApp
from local_ai.client import StreamEvent
from local_ai.memory import BAYMAX_SYSTEM_PROMPT, BaymaxMemoryStore
from local_ai.orchestrator import SKILLS_DIR, list_playbooks, load_matching_playbook
from local_ai.permissions import PermissionMode, ToolAccessPolicy
from local_ai.tools import execute_tool


def test_five_calibrated_playbooks_exist_and_stay_compact() -> None:
    expected = {"android", "web", "deploy", "ai-models", "linux-sys"}
    pbs = list_playbooks(SKILLS_DIR)
    assert {p["name"] for p in pbs} == expected
    for pb in pbs:
        txt = Path(pb["path"]).read_text(encoding="utf-8")
        assert len(txt) < 4000, f"{pb['name']}.md too large ({len(txt)} chars)"
        assert txt.startswith("# ")
        assert ("Fedora 45" in txt) or ("Baymax" in txt)

    android_txt = (SKILLS_DIR / "android.md").read_text(encoding="utf-8")
    assert "jdk-17" in android_txt and "Android/Sdk" in android_txt and "gradle" in android_txt
    deploy_txt = (SKILLS_DIR / "deploy.md").read_text(encoding="utf-8")
    assert "podman" in deploy_txt and "docker" in deploy_txt
    ai_txt = (SKILLS_DIR / "ai-models.md").read_text(encoding="utf-8")
    assert "qwen36-35b-heretic-ram12" in ai_txt and "MTP_DRAFTS=3" in ai_txt


def test_system_prompt_has_lazy_playbook_pointer_under_2000_chars() -> None:
    assert len(BAYMAX_SYSTEM_PROMPT) < 2000
    assert "ONLY when task matches; never unprompted" in BAYMAX_SYSTEM_PROMPT
    assert "skills/{android,web,deploy,ai-models,linux-sys}.md" in BAYMAX_SYSTEM_PROMPT
    assert "Autonomous internet decision" in BAYMAX_SYSTEM_PROMPT
    assert "Local-first self-healing" in BAYMAX_SYSTEM_PROMPT


def test_playbook_read_allowed_from_any_cwd_and_resolves_cleanly(tmp_path: Path) -> None:
    pol = ToolAccessPolicy(cwd=tmp_path, mode=PermissionMode.AUTO_READ)
    assert pol.check("read_file", {"path": "skills/android.md"}) == "allow"
    assert pol.check("read_file", {"path": str(SKILLS_DIR / "web.md")}) == "allow"
    assert pol.check("read_file", {"path": str(SKILLS_DIR / ".." / "src" / "local_ai" / "app.py")}) == "ask"
    assert pol.check("write_file", {"path": str(SKILLS_DIR / "web.md")}) == "ask"
    assert pol.check("read_file", {"path": str(tmp_path.parent / "secret.txt")}) == "ask"

    res = asyncio.run(execute_tool("read_file", {"path": "skills/android.md"}, tmp_path))
    assert res.ok and "Android App Playbook" in res.output


def test_load_matching_playbook_accuracy() -> None:
    assert load_matching_playbook("build an android task manager app with Kotlin Compose")[0] == "android"
    assert load_matching_playbook("create a responsive React Vite dashboard website")[0] == "web"
    assert load_matching_playbook("deploy container with podman and configure systemd service")[0] == "deploy"
    assert load_matching_playbook("benchmark GGUF quantization and MTP tok/s in baymax_engine")[0] == "ai-models"
    assert load_matching_playbook("check fedora rpm version and journalctl background service")[0] == "linux-sys"
    assert load_matching_playbook("write a python fibonacci helper") is None
    assert load_matching_playbook("hello baymax how are you") is None


def test_normal_chat_stays_lazy_while_auto_stage2_and_skills_cmd_work(tmp_path: Path) -> None:
    mem = BaymaxMemoryStore(state_root=tmp_path / ".baymax")
    assert "/skills" in SLASH_COMMANDS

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
        app.plan_mode = "off"
        app.status.online = True
        app.status.model_id = "baymax_v1_35b"
        seen_msgs: list[list[dict[str, Any]]] = []

        async def fake_poll():
            app.status.online = True
            return app.status

        async def fake_gate(msgs, *, model=None, tools=None, dump_hidden=False, cache_slot=0):
            return {"head_loaded": False}

        async def fake_stream(*, model, messages, thinking_level, tools, temperature=None, max_tokens=None):
            seen_msgs.append(list(messages))
            if tools is None:
                bp = {
                    "title": "Demo Site",
                    "architecture_summary": "Static HTML",
                    "required_tools": ["python3"],
                    "expected_artifacts": ["index.html"],
                    "contracts": {"index.html": "landing page"},
                    "milestones": [
                        {
                            "id": "M1",
                            "title": "Write page",
                            "goal": "Create index.html",
                            "files": ["index.html"],
                            "dependencies": [],
                            "verify_cmd": "",
                        }
                    ],
                }
                yield StreamEvent(kind="content", text=json.dumps(bp))
            elif len(seen_msgs) == 3:
                yield StreamEvent(
                    kind="tool_calls",
                    tool_calls=[
                        {
                            "id": "w1",
                            "type": "function",
                            "function": {
                                "name": "write_file",
                                "arguments": json.dumps({"path": "index.html", "content": "<h1>Hi</h1>\n"}),
                            },
                        }
                    ],
                )
            else:
                yield StreamEvent(kind="content", text="ok")
            yield StreamEvent(kind="usage", usage={"prompt_tokens": 20, "completion_tokens": 8})

        app.client.fetch_status = fake_poll  # type: ignore[method-assign]
        app.client.eval_baymax_gate = fake_gate  # type: ignore[method-assign]
        app.client.stream_chat = fake_stream  # type: ignore[method-assign]

        # Normal chat does NOT auto-inject playbook body.
        await app.handle_user_input("what is a REST API in plain English?")
        joined_normal = json.dumps(seen_msgs[0])
        assert "Web & Frontend Playbook" not in joined_normal

        # /auto Stage 2 DOES ground blueprint in matched web playbook.
        target = tmp_path / "site"
        await app.handle_user_input(f"/auto build a responsive website landing page in {target}")
        joined_stage2 = json.dumps(seen_msgs[1])
        assert "Matched Domain Playbook (`skills/web.md`)" in joined_stage2
        assert "v22.24.0" in joined_stage2
        assert (target / "index.html").is_file()

        # /skills lists playbooks and /skills android displays calibrated content.
        await app.handle_user_input("/skills")
        await app.handle_user_input("/skills android")
        out = buf.getvalue()
        assert "On-Demand Playbooks" in out
        assert "Android App Playbook" in out

    asyncio.run(_run())
