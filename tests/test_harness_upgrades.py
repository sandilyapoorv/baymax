"""Tests for the 5 harness upgrades: lexical KB, preflight verifier, ACI receipts, DAG FSM, eval scorecard."""

from __future__ import annotations

import asyncio
import io
import json
import subprocess
import sys
from pathlib import Path

from rich.console import Console

from local_ai.aci import build_error_receipt, check_command_sanity, format_error_receipt
from local_ai.app import BaymaxTerminalApp
from local_ai.client import StreamEvent
from local_ai.kb import BaymaxKnowledgeBase
from local_ai.memory import BaymaxMemoryStore
from local_ai.orchestrator import (
    MilestoneSpec,
    ProjectPlan,
    _topo_sort_milestones,
    build_tool_install_recipe,
    run_project_build,
    run_tooling_self_heal,
)
from local_ai.permissions import PermissionMode
from local_ai.tools import ToolResult, execute_tool


def _fedora_which(name: str) -> str | None:
    return {
        "podman": "/usr/bin/podman",
        "uv": "/home/shiv/.local/bin/uv",
        "pnpm": "/usr/bin/pnpm",
        "npx": "/usr/bin/npx",
        "gcc": "/usr/bin/gcc",
    }.get(name)


def test_lexical_ast_code_kb_stores_no_code_vectors(tmp_path: Path) -> None:
    ws = tmp_path / "proj"
    ws.mkdir()
    (ws / "auth_helper.py").write_text(
        "def refresh_oauth_token(secret: str) -> str:\n    return f'tok:{secret}'\n",
        encoding="utf-8",
    )
    (ws / "NotesScreen.kt").write_text(
        "class NotesScreen {\n    fun showEmptyBanner() = Unit\n}\n",
        encoding="utf-8",
    )
    (ws / "README.md").write_text("# Notes\nUses refresh_oauth_token for auth.\n", encoding="utf-8")

    kb = BaymaxKnowledgeBase(tmp_path / "kb.db")
    kb.index_path(ws, source_kind="workspace")
    stats = kb.stats()
    assert stats["code_vec_bytes"] == 0
    assert stats["vec_bytes"] == 0  # source_kind='workspace' skips embedding generation completely

    py_hits = kb.search("refresh oauth token", source_kind="workspace", limit=4)
    assert any("auth_helper.py" in h["path"] for h in py_hits)
    kt_hits = kb.search("showEmptyBanner", source_kind="workspace", limit=4)
    assert any("NotesScreen.kt" in h["path"] for h in kt_hits)

    # Non-code episodic memory still works cleanly with FTS5 + vectors.
    kb.upsert_episode(title="Fixed Gradle", problem="missing gradle", fix="installed to ~/.local/opt")
    ep_hits = kb.search("gradle local opt", source_kind="episodic", limit=2)
    assert ep_hits and "Fixed Gradle" in ep_hits[0]["title"]


def test_preflight_verifier_blocks_dead_ends_and_allows_safe_commands(tmp_path: Path) -> None:
    assert check_command_sanity("docker build .", which_fn=_fedora_which)["rule"] == "missing_docker"
    assert "podman" in check_command_sanity("docker ps", which_fn=_fedora_which)["suggestion"]
    assert check_command_sanity("pip3 install pytest", which_fn=_fedora_which)["rule"] == "missing_pip3"
    assert "uv pip" in check_command_sanity("pip3 install pytest", which_fn=_fedora_which)["suggestion"]
    assert check_command_sanity("bun install", which_fn=_fedora_which)["rule"] == "missing_bun"
    assert check_command_sanity("dnf install gradle", which_fn=_fedora_which)["rule"] == "dnf_gradle_userspace"
    assert check_command_sanity("sudo dnf install ripgrep", which_fn=_fedora_which)["rule"] == "privileged_dnf"
    assert check_command_sanity("brave-browser --version", which_fn=_fedora_which)["rule"] == "gui_version_probe"
    assert check_command_sanity("vercel deploy", which_fn=_fedora_which)["rule"] == "missing_vercel"
    assert check_command_sanity("clang main.c", which_fn=_fedora_which)["rule"] == "missing_clang"

    # Quoted mentions and read-only queries pass untouched.
    assert check_command_sanity('echo "docker pip3 dnf install gradle"', which_fn=_fedora_which) is None
    assert check_command_sanity("dnf info --installed git", which_fn=_fedora_which) is None
    assert check_command_sanity("podman ps", which_fn=_fedora_which) is None
    assert check_command_sanity("sudo dnf install ripgrep", which_fn=_fedora_which, allow_system_pkg=True) is None

    # End-to-end inside execute_tool("run_command"): blocked without spawning subprocess.
    res = asyncio.run(execute_tool("run_command", {"command": "dnf install gradle"}, tmp_path))
    assert not res.ok
    assert "Blocked (dnf_gradle_userspace)" in res.summary
    assert "~/.local/opt" in res.output


def test_aci_error_receipts_and_app_emit_integration(tmp_path: Path) -> None:
    big_fail = (
        "exit_code: 1\n"
        + "\n".join(f"> Task :app:compile{i} OK" for i in range(40))
        + "\ne: file:///tmp/x/App.kt:27:5 Unresolved reference: MissingVM\n"
        + "BUILD FAILED in 2s\n"
    )
    mem = BaymaxMemoryStore(state_root=tmp_path / ".baymax")
    app = BaymaxTerminalApp(
        base_url="http://127.0.0.1:19999",
        cwd=tmp_path,
        console=Console(file=io.StringIO(), force_terminal=False, width=100),
        memory_store=mem,
    )
    app._turn_raw_outputs = {}
    app._turn_ccr_refs = []
    app._emit_tool_result(
        {"id": "tc1"},
        "run_command",
        "run gradle",
        "",
        ToolResult(False, "exit 1", big_fail),
    )
    tool_msg = app.messages[-1]["content"]
    assert "[aci_receipt]" in tool_msg
    assert "error_type: unresolved_ref" in tool_msg
    assert "App.kt:27" in tool_msg
    assert "ccr:" in tool_msg
    assert app._turn_tool_raw_by_id["tc1"] == big_fail
    assert app._turn_ccr_refs and mem.kb.get_ccr_blob(app._turn_ccr_refs[0]) == big_fail

    # Direct receipt formatter sanity for Python error.
    py_rec = build_error_receipt(
        "run_checks",
        'exit_code: 1\n  File "pkg/mod.py", line 9, in fn\nSyntaxError: invalid syntax\n',
    )
    assert py_rec["error_type"] == "syntax_error"
    assert "pkg/mod.py:9" in format_error_receipt(py_rec)


def test_dag_topo_sort_recipes_and_resume_receipt(tmp_path: Path) -> None:
    # Out-of-order DAG executes M1 -> M2 -> M3.
    ms = [
        MilestoneSpec(id="M3", title="Finish", goal="g", dependencies=["M2"]),
        MilestoneSpec(id="M1", title="Init", goal="g", dependencies=[]),
        MilestoneSpec(id="M2", title="Mid", goal="g", dependencies=["M1"]),
    ]
    ordered, cycles = _topo_sort_milestones(ms)
    assert [m.id for m in ordered] == ["M1", "M2", "M3"] and cycles == []

    # Cycle detected cleanly.
    _, cyc = _topo_sort_milestones(
        [
            MilestoneSpec(id="X", title="X", goal="g", dependencies=["Y"]),
            MilestoneSpec(id="Y", title="Y", goal="g", dependencies=["X"]),
        ]
    )
    assert set(cyc) == {"X", "Y"}

    # Deterministic Gradle recipe includes user-space ~/.local/opt and local.properties.
    rec = build_tool_install_recipe(
        "gradle",
        tmp_path,
        {"android_sdk": "/home/shiv/Android/Sdk", "tools_found": {}},
        which_fn=_fedora_which,
    )
    assert rec is not None and rec["strategy"] == "install_local"
    assert "local.properties" in rec["commands"][0]
    assert "'.local' / 'opt'" in rec["commands"][1]
    assert "'.local' / 'bin'" in rec["commands"][1]

    # Backward-compatible ProjectPlan.load() on legacy JSON without last_error_receipt.
    mem = BaymaxMemoryStore(state_root=tmp_path / ".baymax")
    proj = tmp_path / "app"
    proj.mkdir()
    plan = ProjectPlan(
        job_id="dag_test",
        title="DAG Demo",
        goal="build demo",
        root_dir=str(proj),
        architecture_summary="demo",
        required_tools=["docker"],
        expected_artifacts=["m1.py", "m2.py"],
        milestones=[
            MilestoneSpec(id="M2", title="Dependent", goal="g2", files=["m2.py"], dependencies=["M1"], verify_cmd="true"),
            MilestoneSpec(id="M1", title="Base", goal="g1", files=["m1.py"], dependencies=[], verify_cmd="python3 -c 'import sys; sys.exit(1)'"),
        ],
    )
    pfile = plan.save(mem.root / "tasks")
    loaded = ProjectPlan.load(pfile)
    assert loaded.milestones[0].last_error_receipt == ""

    async def _run_dag() -> None:
        app = BaymaxTerminalApp(
            base_url="http://127.0.0.1:19999",
            cwd=proj,
            console=Console(file=io.StringIO(), force_terminal=False, width=100),
            memory_store=mem,
            mode=PermissionMode.YOLO,
        )
        # Stage 3 substitutes missing docker -> podman with zero LLM calls!
        sub_calls = 0

        async def fail_if_llm_called(**_kw):
            nonlocal sub_calls
            sub_calls += 1
            if False:
                yield StreamEvent(kind="content", text="")

        app.client.stream_chat = fail_if_llm_called  # type: ignore[method-assign]
        resolved, missing = await run_tooling_self_heal(
            plan=plan,
            client=app.client,
            model="baymax_v1_35b",
            memory=mem,
            policy=app.policy,
            governor=app.governor,
        )
        assert "docker->podman" in resolved and missing == [] and sub_calls == 0

        # Stage 4 runs M1 first (fails verify_cmd), skips M2, and persists M1.last_error_receipt.
        step = 0

        async def fake_build_stream(*, model, messages, thinking_level, tools, temperature=None, max_tokens=None):
            nonlocal step
            step += 1
            if step == 1:
                yield StreamEvent(
                    kind="tool_calls",
                    tool_calls=[
                        {
                            "id": "w1",
                            "type": "function",
                            "function": {
                                "name": "write_file",
                                "arguments": json.dumps({"path": "m1.py", "content": "X = 1\n"}),
                            },
                        }
                    ],
                )
            else:
                yield StreamEvent(kind="content", text="done")

        app.client.stream_chat = fake_build_stream  # type: ignore[method-assign]
        res = await run_project_build(
            plan=plan,
            client=app.client,
            model="baymax_v1_35b",
            memory=mem,
            policy=app.policy,
            governor=app.governor,
        )
        assert not res["ok"] and res["stage"] == "blocked"
        assert res["failed"] == ["M1"] and res["skipped"] == ["M2"]
        assert "[aci_receipt]" in res["error_receipts"]["M1"]
        reloaded = ProjectPlan.load(mem.root / "tasks" / "dag_test" / "plan.json")
        m1_saved = next(m for m in reloaded.milestones if m.id == "M1")
        assert "[aci_receipt]" in m1_saved.last_error_receipt

    asyncio.run(_run_dag())


def test_eval_harness_scorecard_passes() -> None:
    script = Path(__file__).resolve().parents[1] / "scripts" / "eval_harness.py"
    proc = subprocess.run(
        [sys.executable, str(script)],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr
    assert "10/10 PASSED" in proc.stdout


def test_auto_blueprint_max_effort_retry_logging_and_warm_timeout(tmp_path: Path) -> None:
    import inspect
    from local_ai.client import BaymaxClient
    from local_ai.harness import LoadBudget
    from local_ai.orchestrator import draft_project_blueprint

    # 1. Startup warm_static_prefix timeout bumped past cold 2165-token prefill.
    sig = inspect.signature(BaymaxClient.warm_static_prefix)
    assert float(sig.parameters["timeout_s"].default) >= 60.0

    # 2. /auto plans at xhigh even under `tight` pressure, saves failed attempt, retries off+json_object,
    #    drops Stage 4 execution to `low`, and logs user + assistant entries to .baymax/chats/*.jsonl.
    mem = BaymaxMemoryStore(state_root=tmp_path / ".baymax")
    proj = tmp_path / "calc_proj"
    proj.mkdir()

    async def _run() -> None:
        buf = io.StringIO()
        app = BaymaxTerminalApp(
            base_url="http://127.0.0.1:19999",
            cwd=proj,
            console=Console(file=buf, force_terminal=False, width=120),
            memory_store=mem,
            mode=PermissionMode.AUTO_EDIT,
        )
        app.status.online = True
        app.status.model_id = "baymax_v1_35b"
        app.governor.current_budget = lambda _snap=None: LoadBudget(  # type: ignore[method-assign]
            pressure="tight",
            max_context_chars=54_000,
            keep_recent_tools=2,
            max_thinking="low",
            default_max_tokens=3400,
        )

        calls: list[dict[str, object]] = []
        progress_msgs: list[str] = []

        async def fake_stream(
            *,
            model,
            messages,
            thinking_level,
            tools,
            temperature=None,
            max_tokens=None,
            response_format=None,
        ):
            calls.append(
                {
                    "thinking_level": thinking_level,
                    "max_tokens": max_tokens,
                    "response_format": response_format,
                    "tools": bool(tools),
                }
            )
            if len(calls) == 1:
                # Simulate truncated xhigh reasoning hitting length cap with no closed JSON.
                yield StreamEvent(kind="reasoning", text="thinking deeply about calculator...")
                yield StreamEvent(kind="content", text='{"title": "Calc", "milestones": [')
                yield StreamEvent(kind="done", finish_reason="length")
            elif len(calls) == 2:
                bp = {
                    "title": "Simple Calculator",
                    "architecture_summary": "CLI calculator.",
                    "required_tools": ["python3"],
                    "expected_artifacts": ["calc.py"],
                    "contracts": {"calc.py": "exports add(a,b)->int"},
                    "milestones": [
                        {
                            "id": "M1",
                            "title": "Write calc.py",
                            "goal": "Implement add.",
                            "files": ["calc.py"],
                            "dependencies": [],
                            "verify_cmd": "python3 -c 'import calc; assert calc.add(2,3)==5'",
                        }
                    ],
                }
                yield StreamEvent(kind="content", text=json.dumps(bp))
                yield StreamEvent(kind="done", finish_reason="stop")
            elif len(calls) == 3:
                yield StreamEvent(
                    kind="tool_calls",
                    tool_calls=[
                        {
                            "id": "w1",
                            "type": "function",
                            "function": {
                                "name": "write_file",
                                "arguments": json.dumps({"path": "calc.py", "content": "def add(a: int, b: int) -> int:\n    return a + b\n"}),
                            },
                        }
                    ],
                )
            else:
                yield StreamEvent(kind="content", text="done")

        app.client.stream_chat = fake_stream  # type: ignore[method-assign]
        await app._run_autonomous_fsm(f"a simple calculator in {proj}")

        # Attempt 1: xhigh + 6144; Attempt 2: off + json_object; Stage 4: low.
        assert calls[0]["thinking_level"] == "xhigh" and calls[0]["max_tokens"] == 6144
        assert calls[1]["thinking_level"] == "off" and calls[1]["response_format"] == {"type": "json_object"}
        assert calls[2]["thinking_level"] == "low"
        assert "COMPLETE" in app.last_answer
        # Full Implementation Plan panel printed and live tool progress emitted.
        out_txt = buf.getvalue()
        assert "Implementation Plan" in out_txt and "Simple Calculator" in out_txt
        assert "M1 write_file calc.py -> ok" in out_txt

        # Raw failure dump preserved for debugging.
        dumps = list((mem.root / "tasks" / "failed_blueprints").glob("*_a1.txt"))
        assert len(dumps) == 1 and "finish_reason: length" in dumps[0].read_text(encoding="utf-8")

        # Chat history logged both /auto goal, implementation plan, and assistant result.
        chat_files = list((mem.root / "chats").glob("*.jsonl"))
        assert chat_files
        chat_txt = chat_files[0].read_text(encoding="utf-8")
        assert "/auto a simple calculator" in chat_txt and "Implementation Plan" in chat_txt and "COMPLETE" in chat_txt

        # Android blueprints referencing gradle auto-add `gradle` to required_tools so Stage 3 catches it.
        from local_ai.orchestrator import format_plan_summary, parse_blueprint_json
        android_bp = parse_blueprint_json(
            json.dumps(
                {
                    "title": "Material Calc",
                    "architecture_summary": "Kotlin Compose calc",
                    "required_tools": ["java", "javac"],
                    "milestones": [
                        {
                            "id": "M1",
                            "title": "Skeleton",
                            "goal": "Create build.gradle.kts",
                            "files": ["build.gradle.kts"],
                            "dependencies": [],
                            "verify_cmd": "./gradlew assembleDebug",
                        }
                    ],
                }
            ),
            root=proj,
            goal="android calculator app",
        )
        assert "gradle" in android_bp.required_tools
        assert "Milestones (1):" in format_plan_summary(android_bp)

        # Verify on_progress fires cleanly when called directly.
        calls.clear()
        bp = await draft_project_blueprint(
            client=app.client,
            model="baymax_v1_35b",
            root=proj,
            goal="calc",
            governor=app.governor,
            autonomous=True,
            tasks_root=mem.root / "tasks",
            on_progress=progress_msgs.append,
        )
        assert bp.title == "Simple Calculator"
        assert any("effort=xhigh" in m for m in progress_msgs)
        assert any("retrying JSON-only" in m for m in progress_msgs)

    asyncio.run(_run())


def test_build_mode_shows_plan_pauses_and_reports_step_limit(tmp_path: Path) -> None:
    mem = BaymaxMemoryStore(state_root=tmp_path / ".baymax")
    proj = tmp_path / "tasker_demo"
    proj.mkdir()

    async def _run() -> None:
        buf = io.StringIO()
        app = BaymaxTerminalApp(
            base_url="http://127.0.0.1:19999",
            cwd=proj,
            console=Console(file=buf, force_terminal=False, width=120),
            memory_store=mem,
            mode=PermissionMode.AUTO_EDIT,
        )
        app.status.online = True
        app.status.model_id = "baymax_v1_35b"

        decisions = iter(["deny", "once"])
        plan_prompts: list[str] = []

        async def fake_approval(tool_name, args, headline, body):
            if tool_name == "build_plan":
                plan_prompts.append(headline)
                return next(decisions), ""
            return "once", ""

        app.approval_handler = fake_approval  # type: ignore[assignment]

        async def fake_stream(*, model, messages, thinking_level, tools, temperature=None, max_tokens=None, response_format=None):
            if tools is None:
                bp = {
                    "title": "Tasker Demo",
                    "architecture_summary": "Simple module",
                    "required_tools": ["python3"],
                    "expected_artifacts": ["tasker.py"],
                    "contracts": {"tasker.py": "exports add_task(title)->str"},
                    "milestones": [
                        {
                            "id": "M1",
                            "title": "Write tasker.py",
                            "goal": "Implement add_task.",
                            "files": ["tasker.py"],
                            "dependencies": [],
                            "verify_cmd": "python3 -c 'import tasker; assert tasker.add_task(\"a\") == \"a\"'",
                        }
                    ],
                }
                yield StreamEvent(kind="content", text=json.dumps(bp))
                yield StreamEvent(kind="done", finish_reason="stop")
            elif not (proj / "tasker.py").exists():
                assert "Already installed tools (do NOT reinstall" in messages[1]["content"]
                yield StreamEvent(
                    kind="tool_calls",
                    tool_calls=[
                        {
                            "id": "w1",
                            "type": "function",
                            "function": {
                                "name": "write_file",
                                "arguments": json.dumps({"path": "tasker.py", "content": "def add_task(t: str) -> str:\n    return t\n"}),
                            },
                        }
                    ],
                )
            else:
                yield StreamEvent(kind="content", text="done")

        app.client.stream_chat = fake_stream  # type: ignore[method-assign]

        # 1. Declining the plan in /build pauses cleanly without writing any files.
        await app.handle_user_input("/build make a tiny tasker")
        assert len(plan_prompts) == 1
        assert "Implementation Plan" in buf.getvalue()
        assert "paused after Implementation Plan" in app.last_answer
        assert not (proj / "tasker.py").exists()

        # 2. Approving the plan proceeds and finishes cleanly.
        await app.handle_user_input("/build make a tiny tasker")
        assert len(plan_prompts) == 2
        assert (proj / "tasker.py").is_file()
        assert "M1 write_file tasker.py -> ok" in buf.getvalue()

        # 3. Hitting max_steps_per_milestone while still calling tools reports an honest step-limit receipt.
        plan_lim = ProjectPlan(
            job_id="step_lim",
            title="Limit Test",
            goal="loop",
            root_dir=str(proj),
            architecture_summary="demo",
            milestones=[MilestoneSpec(id="M1", title="Loop", goal="g", files=["x.py"])],
        )

        async def loop_stream(*, model, messages, thinking_level, tools, temperature=None, max_tokens=None):
            yield StreamEvent(
                kind="tool_calls",
                tool_calls=[{"id": "r1", "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": "tasker.py"})}}],
            )

        app.client.stream_chat = loop_stream  # type: ignore[method-assign]
        res_lim = await run_project_build(
            plan=plan_lim,
            client=app.client,
            model="baymax_v1_35b",
            memory=mem,
            policy=app.policy,
            governor=app.governor,
            max_steps_per_milestone=2,
        )
        assert not res_lim["ok"]
        assert "Hit step limit (2/2)" in res_lim["error_receipts"]["M1"]

    asyncio.run(_run())


def test_replay_broken_android_plan_sanitizer_delivery_and_truncated_recovery(tmp_path: Path) -> None:
    """Replay the exact 20261225_121924_b1a6b4 Android failure modes and confirm every fix."""
    from local_ai.orchestrator import _detect_delivery_hooks, sanitize_project_plan

    proj = tmp_path / "calc_replay"
    proj.mkdir()
    mem = BaymaxMemoryStore(state_root=tmp_path / ".baymax")

    broken_goal = (
        "make an android app basic calculator in kotlin material you, after every phase make md file "
        "and send it to my phone connected through kde connect, also ping the phone whenever you complete a phase, "
        "and send me the apk to my phone connected through kde connect"
    )
    plan = ProjectPlan(
        job_id="replay_b1a6b4",
        title="BaymaxBasicCalculator",
        goal=broken_goal,
        root_dir=str(proj),
        architecture_summary="Kotlin + Compose + Room Android calculator",
        required_tools=["python3", "java", "kotlinc", "adb"],
        expected_artifacts=["phase_1.md"],
        milestones=[
            MilestoneSpec(
                id="M1",
                title="Project Config",
                goal="Create config",
                files=[str(proj / "settings.gradle.kts"), "/home/shiv/.local/opt/gradle-8.x", "/home/shiv/.local/bin/gradle"],
                dependencies=[],
                verify_cmd="./gradlew -v && curl -fsSL https://services.gradle.org/distributions/gradle-8.7-bin.zip -o /tmp/g.zip && test -s settings.gradle.kts",
            ),
            MilestoneSpec(
                id="M2",
                title="Data Layer",
                goal="Create Room entity",
                files=["app/src/main/java/com/baymax/calc/HistoryEntity.kt"],
                dependencies=["M1"],
                verify_cmd="kotlinc -cp app/src/main/java -d app/build/classes -Xplugin=room-compiler-plugin.jar",
            ),
            MilestoneSpec(
                id="M3",
                title="APK Build",
                goal="Build debug APK",
                files=["app/build/outputs/apk/debug/app-debug.apk"],
                dependencies=["M2"],
                verify_cmd="./gradlew assembleDebug --no-daemon",
            ),
        ],
    )

    repairs = sanitize_project_plan(plan)
    assert repairs
    assert "kotlinc" not in plan.required_tools
    assert "gradle" in plan.required_tools
    assert plan.milestones[0].files == ["settings.gradle.kts"]
    assert "./gradlew" not in plan.milestones[0].verify_cmd
    assert "gradle-8.7-bin.zip" not in plan.milestones[0].verify_cmd
    assert "gradle -v" in plan.milestones[0].verify_cmd
    assert "kotlinc" not in plan.milestones[1].verify_cmd
    assert "test -s" in plan.milestones[1].verify_cmd
    assert "gradle assembleDebug --no-daemon" in plan.milestones[2].verify_cmd

    hooks = _detect_delivery_hooks(broken_goal, plan.expected_artifacts)
    assert hooks == {
        "wants_phase_md": True,
        "wants_kde_connect": True,
        "wants_send_md": True,
        "wants_send_apk": True,
    }

    # Verify truncated <tool_call> triggers single-file retry nudge, valid file is kept even if verify_cmd fails,
    # and phase_1.md is written deterministically when a milestone passes.
    async def _run() -> None:
        app = BaymaxTerminalApp(
            base_url="http://127.0.0.1:19999",
            cwd=proj,
            console=Console(file=io.StringIO(), force_terminal=False, width=120),
            memory_store=mem,
            mode=PermissionMode.YOLO,
        )

        # Case A: truncated <tool_call> -> retry -> valid file written -> verify_cmd passes -> phase_1.md emitted.
        p_ok = ProjectPlan(
            job_id="trunc_recover",
            title="Recover Demo",
            goal=broken_goal,
            root_dir=str(proj),
            architecture_summary="demo",
            milestones=[
                MilestoneSpec(
                    id="M1",
                    title="Config",
                    goal="Write cfg.py",
                    files=["cfg.py"],
                    verify_cmd="test -s cfg.py",
                )
            ],
        )
        turn = 0

        async def trunc_stream(*, model, messages, thinking_level, tools, temperature=None, max_tokens=None):
            nonlocal turn
            turn += 1
            if turn == 1:
                assert "Original User Goal:" in messages[1]["content"]
                assert "1-2 files per turn" in messages[1]["content"]
                yield StreamEvent(kind="content", text='<tool_call>{"name": "write_file", "arguments": {"path": "cfg.py"')
            elif turn == 2:
                assert "truncated or failed to parse" in messages[-1]["content"]
                yield StreamEvent(
                    kind="tool_calls",
                    tool_calls=[
                        {
                            "id": "w1",
                            "type": "function",
                            "function": {"name": "write_file", "arguments": json.dumps({"path": "cfg.py", "content": "OK = True\n"})},
                        }
                    ],
                )
            else:
                yield StreamEvent(kind="content", text="done")

        app.client.stream_chat = trunc_stream  # type: ignore[method-assign]
        res_ok = await run_project_build(
            plan=p_ok,
            client=app.client,
            model="baymax_v1_35b",
            memory=mem,
            policy=app.policy,
            governor=app.governor,
        )
        assert res_ok["ok"] is True
        assert "phase_1.md" in res_ok["phase_reports"]
        assert (proj / "phase_1.md").is_file() and (proj / "cfg.py").is_file()

        # Case B: syntactically valid file + failing verify_cmd -> KEEP calibrated file on disk (don't wipe!).
        p_keep = ProjectPlan(
            job_id="keep_valid",
            title="Keep Valid",
            goal="build valid module",
            root_dir=str(proj),
            architecture_summary="demo",
            milestones=[
                MilestoneSpec(
                    id="M1",
                    title="Keep",
                    goal="Write valid.py",
                    files=["valid.py"],
                    verify_cmd="python3 -c 'import sys; sys.exit(1)'",
                )
            ],
        )
        wrote_valid = False

        async def keep_stream(*, model, messages, thinking_level, tools, temperature=None, max_tokens=None):
            nonlocal wrote_valid
            if not wrote_valid:
                wrote_valid = True
                yield StreamEvent(
                    kind="tool_calls",
                    tool_calls=[
                        {
                            "id": "wv",
                            "type": "function",
                            "function": {"name": "write_file", "arguments": json.dumps({"path": "valid.py", "content": "VAL = 7\n"})},
                        }
                    ],
                )
            else:
                yield StreamEvent(kind="content", text="done")

        app.client.stream_chat = keep_stream  # type: ignore[method-assign]
        res_keep = await run_project_build(
            plan=p_keep,
            client=app.client,
            model="baymax_v1_35b",
            memory=mem,
            policy=app.policy,
            governor=app.governor,
        )
        assert not res_keep["ok"]
        assert (proj / "valid.py").is_file()  # valid calibrated file preserved for /resume-build!

        # Case C: stale ./gradlew receipt + stale kotlinc hard_blocker cleared;
        # hitting step limit keeps valid file on disk, overwrites receipt, and writes trace.log.
        p_stale = ProjectPlan(
            job_id="stale_fix",
            title="Stale Fix",
            goal="android app",
            root_dir=str(proj),
            architecture_summary="Kotlin Gradle app",
            required_tools=["java", "kotlinc"],
            hard_blockers=["Missing tool `kotlinc` (could not install in user space)"],
            milestones=[
                MilestoneSpec(
                    id="M1",
                    title="Keep On Limit",
                    goal="Write keep.py",
                    files=["keep.py", "missing.py"],
                    verify_cmd="gradle -v",
                    last_error_receipt="headline: [M1] bash: line 1: ./gradlew: No such file or directory",
                )
            ],
        )
        s_reps = sanitize_project_plan(p_stale)
        assert s_reps
        assert p_stale.hard_blockers == []
        assert p_stale.milestones[0].last_error_receipt == ""

        p_stale.milestones[0].last_error_receipt = "old stale receipt that must be overwritten"
        wrote_keep = False

        async def limit_keep_stream(*, model, messages, thinking_level, tools, temperature=None, max_tokens=None):
            nonlocal wrote_keep
            if not wrote_keep:
                wrote_keep = True
                yield StreamEvent(
                    kind="tool_calls",
                    tool_calls=[
                        {
                            "id": "wk",
                            "type": "function",
                            "function": {"name": "write_file", "arguments": json.dumps({"path": "keep.py", "content": "KEEP = 1\n"})},
                        }
                    ],
                )
            else:
                yield StreamEvent(
                    kind="tool_calls",
                    tool_calls=[
                        {"id": "rk", "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": "keep.py"})}}
                    ],
                )

        app.client.stream_chat = limit_keep_stream  # type: ignore[method-assign]
        res_stale = await run_project_build(
            plan=p_stale,
            client=app.client,
            model="baymax_v1_35b",
            memory=mem,
            policy=app.policy,
            governor=app.governor,
            max_steps_per_milestone=2,
        )
        assert not res_stale["ok"]
        assert (proj / "keep.py").is_file()  # valid file kept on step limit!
        assert "Hit step limit (2/2)" in res_stale["error_receipts"]["M1"]
        assert "old stale receipt" not in res_stale["error_receipts"]["M1"]
        trace_p = Path(res_stale["trace_path"])
        assert trace_p.is_file() and "write_file keep.py -> ok" in trace_p.read_text(encoding="utf-8")

    asyncio.run(_run())


def test_stage4_think_overflow_missing_files_and_readonly_loop_breaker(tmp_path: Path) -> None:
    proj = tmp_path / "stage4_guards"
    proj.mkdir()
    mem = BaymaxMemoryStore(state_root=tmp_path / ".baymax")

    async def _run() -> None:
        buf = io.StringIO()
        app = BaymaxTerminalApp(
            base_url="http://127.0.0.1:19999",
            cwd=tmp_path,
            console=Console(file=buf, force_terminal=False, width=120),
            memory_store=mem,
            mode=PermissionMode.YOLO,
        )
        app.status.online = True
        app.status.model_id = "baymax_v1_35b"

        # 1. Step 0 reasoning overflow (> 1800 chars, 0 content/tools) retries immediately with effort=off.
        p1 = ProjectPlan(
            job_id="think_ovf",
            title="Overflow Recovery",
            goal="write a.py",
            root_dir=str(proj),
            architecture_summary="demo",
            milestones=[MilestoneSpec(id="M1", title="Write a", goal="g", files=["a.py"], verify_cmd="test -s a.py")],
        )
        t1_calls: list[str] = []

        async def ovf_stream(*, model, messages, thinking_level, tools, temperature=None, max_tokens=None):
            t1_calls.append(thinking_level)
            if len(t1_calls) == 1:
                assert "MISSING (create directly with write_file" in messages[1]["content"]
                yield StreamEvent(kind="reasoning", text="r" * 2000)
            elif len(t1_calls) == 2:
                assert thinking_level == "off"
                yield StreamEvent(
                    kind="tool_calls",
                    tool_calls=[
                        {
                            "id": "wa",
                            "type": "function",
                            "function": {"name": "write_file", "arguments": json.dumps({"path": "a.py", "content": "A = 1\n"})},
                        }
                    ],
                )
            else:
                yield StreamEvent(kind="content", text="done")

        app.client.stream_chat = ovf_stream  # type: ignore[method-assign]
        res1 = await run_project_build(
            plan=p1, client=app.client, model="baymax_v1_35b", memory=mem, policy=app.policy, governor=app.governor
        )
        assert res1["ok"] is True
        assert t1_calls[0] == "low" and t1_calls[1] == "off"
        assert "thinking overflow" in Path(res1["trace_path"]).read_text(encoding="utf-8")

        # 2. Saying "All done" with 0 target files created fails with [missing_files] (NOT verify_cmd), then succeeds.
        p2_dir = tmp_path / "missing_guard"
        p2_dir.mkdir()
        p2 = ProjectPlan(
            job_id="miss_guard",
            title="Missing Guard",
            goal="write b.py",
            root_dir=str(p2_dir),
            architecture_summary="demo",
            milestones=[MilestoneSpec(id="M1", title="Write b", goal="g", files=["b.py"], verify_cmd="python3 -c 'import sys; sys.exit(99)'")],
        )
        t2_step = 0
        saw_missing_nudge = False

        async def miss_stream(*, model, messages, thinking_level, tools, temperature=None, max_tokens=None):
            nonlocal t2_step, saw_missing_nudge
            t2_step += 1
            if t2_step == 1:
                yield StreamEvent(kind="content", text="All done!")
            elif t2_step == 2:
                saw_missing_nudge = "[missing_files]" in messages[-1]["content"] and "b.py" in messages[-1]["content"]
                yield StreamEvent(
                    kind="tool_calls",
                    tool_calls=[
                        {
                            "id": "wb",
                            "type": "function",
                            "function": {"name": "write_file", "arguments": json.dumps({"path": "b.py", "content": "B = 2\n"})},
                        }
                    ],
                )
            else:
                yield StreamEvent(kind="content", text="done")

        app.client.stream_chat = miss_stream  # type: ignore[method-assign]
        res2 = await run_project_build(
            plan=p2, client=app.client, model="baymax_v1_35b", memory=mem, policy=app.policy, governor=app.governor
        )
        assert saw_missing_nudge is True
        assert not res2["ok"]  # b.py exists now, so verify_cmd exit 99 runs and fails legitimately.
        assert (p2_dir / "b.py").is_file()

        # 3. Two consecutive list_dir steps while c.py is missing triggers [Loop guard] naming c.py.
        p3_dir = tmp_path / "loop_guard"
        p3_dir.mkdir()
        p3 = ProjectPlan(
            job_id="ro_loop",
            title="RO Loop",
            goal="write c.py",
            root_dir=str(p3_dir),
            architecture_summary="demo",
            milestones=[MilestoneSpec(id="M1", title="Write c", goal="g", files=["c.py"], verify_cmd="test -s c.py")],
        )
        t3_step = 0
        saw_loop_guard = False

        async def ro_stream(*, model, messages, thinking_level, tools, temperature=None, max_tokens=None):
            nonlocal t3_step, saw_loop_guard
            t3_step += 1
            if t3_step in (1, 2):
                yield StreamEvent(
                    kind="tool_calls",
                    tool_calls=[{"id": f"ld{t3_step}", "type": "function", "function": {"name": "list_dir", "arguments": "{}"}}],
                )
            elif t3_step == 3:
                saw_loop_guard = any(
                    m.get("role") == "user" and "[Loop guard]" in str(m.get("content") or "") and "c.py" in str(m.get("content") or "")
                    for m in messages
                )
                yield StreamEvent(
                    kind="tool_calls",
                    tool_calls=[
                        {
                            "id": "wc",
                            "type": "function",
                            "function": {"name": "write_file", "arguments": json.dumps({"path": "c.py", "content": "C = 3\n"})},
                        }
                    ],
                )
            else:
                yield StreamEvent(kind="content", text="done")

        app.client.stream_chat = ro_stream  # type: ignore[method-assign]
        res3 = await run_project_build(
            plan=p3, client=app.client, model="baymax_v1_35b", memory=mem, policy=app.policy, governor=app.governor
        )
        assert saw_loop_guard is True and res3["ok"] is True

        # 4. /resume-build switches app.cwd and app.policy.cwd to plan.root_dir.
        p3.save(mem.root / "tasks")
        app.cwd = tmp_path
        app.policy.set_cwd(tmp_path)
        await app.handle_user_input("/resume-build ro_loop")
        assert app.cwd == p3_dir.resolve()
        assert app.policy.cwd == p3_dir.resolve()

    asyncio.run(_run())


def test_stage4_partial_tool_recovery_truncation_discard_and_preserve_valid_files(tmp_path: Path) -> None:
    from local_ai.harness import LoadBudget

    proj = tmp_path / "partial_recovery"
    proj.mkdir()
    mem = BaymaxMemoryStore(state_root=tmp_path / ".baymax")

    async def _run() -> None:
        app = BaymaxTerminalApp(
            base_url="http://127.0.0.1:19999",
            cwd=proj,
            console=Console(file=io.StringIO(), force_terminal=False, width=120),
            memory_store=mem,
            mode=PermissionMode.YOLO,
        )
        app.status.online = True
        app.status.model_id = "baymax_v1_35b"
        # Simulate critical host RAM budget (default_max_tokens=1400): Stage 4 must floor at >= 3200.
        app.governor.current_budget = lambda _snap=None: LoadBudget(  # type: ignore[method-assign]
            pressure="critical",
            max_context_chars=24_000,
            keep_recent_tools=2,
            max_thinking="off",
            default_max_tokens=1400,
        )

        # Case 1: 1 complete <tool_call> + 1 truncated trailing <tool_call> recovers & executes the first;
        # next step gets unrecoverable truncated <tool_call>, which is discarded (NOT echoed in context),
        # bumps temperature to 0.35, and preserves the valid first file on [missing_files] failure.
        plan = ProjectPlan(
            job_id="part_rec",
            title="Partial Recovery",
            goal="write first.py and second.py",
            root_dir=str(proj),
            architecture_summary="demo",
            milestones=[
                MilestoneSpec(
                    id="M1",
                    title="Two files",
                    goal="Write first.py and second.py",
                    files=["first.py", "second.py"],
                    verify_cmd="test -s first.py && test -s second.py",
                )
            ],
        )

        seen_max_tokens: list[int | None] = []
        seen_temps: list[float | None] = []
        step = 0
        saw_discarded_marker = False
        saw_raw_broken_blob = False

        async def rec_stream(*, model, messages, thinking_level, tools, temperature=None, max_tokens=None):
            nonlocal step, saw_discarded_marker, saw_raw_broken_blob
            step += 1
            seen_max_tokens.append(max_tokens)
            seen_temps.append(temperature)
            if step == 1:
                partial = (
                    '<tool_call>{"name": "write_file", "arguments": {"path": "first.py", "content": "FIRST = 1\\n"}}</tool_call>\n'
                    '<tool_call>{"name": "write_file", "arguments": {"path": "second.py", "content": "UNFINISHED'
                )
                yield StreamEvent(kind="content", text=partial)
            elif step == 2:
                # Truly truncated single call — must be discarded from context and bump next temp to 0.35.
                broken = '<tool_call>{"name": "write_file", "arguments": {"path": "second.py", "content": "BROKEN_BLOB_999'
                yield StreamEvent(kind="content", text=broken)
            elif step == 3:
                saw_discarded_marker = any(m.get("content") == "(truncated tool call discarded)" for m in messages)
                saw_raw_broken_blob = any("BROKEN_BLOB_999" in str(m.get("content") or "") for m in messages)
                yield StreamEvent(kind="content", text="done")
            else:
                yield StreamEvent(kind="content", text="done")

        app.client.stream_chat = rec_stream  # type: ignore[method-assign]
        res = await run_project_build(
            plan=plan,
            client=app.client,
            model="baymax_v1_35b",
            memory=mem,
            policy=app.policy,
            governor=app.governor,
            max_steps_per_milestone=4,
        )
        assert not res["ok"]
        assert all((mt or 0) >= 3200 for mt in seen_max_tokens)
        assert seen_temps[0] == 0.15 and seen_temps[2] == 0.35
        assert saw_discarded_marker is True and saw_raw_broken_blob is False
        # Valid first.py recovered from partial output MUST stay on disk!
        assert (proj / "first.py").is_file() and "FIRST = 1" in (proj / "first.py").read_text(encoding="utf-8")
        assert not (proj / "second.py").exists()

    asyncio.run(_run())


def test_stage4_auto_completes_on_last_file_and_resumes_already_valid_milestone(tmp_path: Path) -> None:
    proj = tmp_path / "autocomplete_proj"
    proj.mkdir()
    mem = BaymaxMemoryStore(state_root=tmp_path / ".baymax")

    async def _run() -> None:
        app = BaymaxTerminalApp(
            base_url="http://127.0.0.1:19999",
            cwd=proj,
            console=Console(file=io.StringIO(), force_terminal=False, width=120),
            memory_store=mem,
            mode=PermissionMode.YOLO,
        )
        app.status.online = True
        app.status.model_id = "baymax_v1_35b"

        # 1. Auto-complete immediately after writing the last target file (no wandering into extra commands).
        p_auto = ProjectPlan(
            job_id="auto_done",
            title="Auto Done",
            goal="write f1.py",
            root_dir=str(proj),
            architecture_summary="demo",
            milestones=[MilestoneSpec(id="M1", title="One file", goal="g", files=["f1.py"], verify_cmd="test -s f1.py")],
        )
        calls_auto = 0

        async def wander_stream(*, model, messages, thinking_level, tools, temperature=None, max_tokens=None):
            nonlocal calls_auto
            calls_auto += 1
            if calls_auto == 1:
                yield StreamEvent(
                    kind="tool_calls",
                    tool_calls=[
                        {
                            "id": "wf1",
                            "type": "function",
                            "function": {"name": "write_file", "arguments": json.dumps({"path": "f1.py", "content": "OK = 1\n"})},
                        }
                    ],
                )
            else:
                yield StreamEvent(
                    kind="tool_calls",
                    tool_calls=[
                        {"id": f"rc{calls_auto}", "type": "function", "function": {"name": "run_command", "arguments": json.dumps({"command": "echo wandering"})}}
                    ],
                )

        app.client.stream_chat = wander_stream  # type: ignore[method-assign]
        res_auto = await run_project_build(
            plan=p_auto, client=app.client, model="baymax_v1_35b", memory=mem, policy=app.policy, governor=app.governor
        )
        assert res_auto["ok"] is True and calls_auto == 1
        assert "auto-completing milestone" in Path(res_auto["trace_path"]).read_text(encoding="utf-8")

        # 2. Resumed `failed` milestone whose files are already complete & passing marks done with 0 LLM calls.
        p2_dir = tmp_path / "resume_fast"
        p2_dir.mkdir()
        (p2_dir / "m1.py").write_text("M1 = 1\n", encoding="utf-8")
        p_res = ProjectPlan(
            job_id="resume_fast",
            title="Resume Fast",
            goal="build app and make md file after every phase",
            root_dir=str(p2_dir),
            architecture_summary="demo",
            milestones=[
                MilestoneSpec(id="M1", title="Base", goal="g1", files=["m1.py"], verify_cmd="test -s m1.py", status="failed"),
                MilestoneSpec(id="M2", title="Next", goal="g2", files=["m2.py"], dependencies=["M1"], verify_cmd="test -s m2.py"),
            ],
        )
        m_calls: list[str] = []

        async def m2_only_stream(*, model, messages, thinking_level, tools, temperature=None, max_tokens=None):
            joined = str(messages[1]["content"])
            m_calls.append("M1" if "| M1]" in joined else "M2")
            yield StreamEvent(
                kind="tool_calls",
                tool_calls=[
                    {
                        "id": "wm2",
                        "type": "function",
                        "function": {"name": "write_file", "arguments": json.dumps({"path": "m2.py", "content": "M2 = 2\n"})},
                    }
                ],
            )

        app.client.stream_chat = m2_only_stream  # type: ignore[method-assign]
        res_fast = await run_project_build(
            plan=p_res, client=app.client, model="baymax_v1_35b", memory=mem, policy=app.policy, governor=app.governor
        )
        assert res_fast["ok"] is True
        assert m_calls == ["M2"]  # Zero LLM calls spent on already-complete M1!
        assert res_fast["completed"] == ["M1", "M2"]
        assert "phase_1.md" in res_fast["phase_reports"] and "phase_2.md" in res_fast["phase_reports"]

    asyncio.run(_run())


def test_android_playbook_static_gradle_audit_and_stage4_config_preflight(tmp_path: Path) -> None:
    from local_ai.orchestrator import SKILLS_DIR, audit_workspace_files, sanitize_project_plan

    # 1. Upgraded android.md stays < 4000 chars and includes verified Gradle 8.7 + Compose stack.
    android_txt = (SKILLS_DIR / "android.md").read_text(encoding="utf-8")
    assert len(android_txt) < 4000
    for needle in ('com.android.application', 'include(":app")', 'isMinifyEnabled', 'compose-bom:2024.09.00', 'gradle wrapper'):
        assert needle in android_txt

    # 2. Static audit catches every real Android/Gradle mistake from the calculator workspace.
    bad_dir = tmp_path / "bad_android"
    (bad_dir / "app" / "src" / "main").mkdir(parents=True)
    (bad_dir / "gradle" / "wrapper").mkdir(parents=True)
    (bad_dir / "settings.gradle.kts").write_text('rootProject.name = "Bad"\n', encoding="utf-8")
    (bad_dir / "build.gradle.kts").write_text("// empty root build\n", encoding="utf-8")
    (bad_dir / "app" / "build.gradle.kts").write_text(
        'android { buildTypes { release { minifyEnabled = true } } packaging { resources { excludes { "META-INF/A" } } } }\n'
        'dependencies { implementation("org.jetbrains.kotlin:kotlin-stdlib:$kotlin_version"); '
        'implementation("com.google.android.material:material:5.2.0"); '
        'implementation("androidx.compose:compose-runtime:1.6.8") }\n',
        encoding="utf-8",
    )
    (bad_dir / "gradle.properties").write_text("// bad comment\nandroid.enableR8=true\n", encoding="utf-8")
    (bad_dir / "local.properties").write_text("sdk.dir=/home/shiv/Android/Sdk\nndk.dir=/nonexistent/ndk\n", encoding="utf-8")
    (bad_dir / "app" / "src" / "main" / "AndroidManifest.xml").write_text(
        '<manifest package="com.bad"><application android:icon="@mipmap/ic_launcher" android:theme="@style/Theme.Missing"/></manifest>\n',
        encoding="utf-8",
    )
    (bad_dir / "gradle" / "wrapper" / "gradle-wrapper.jar").write_bytes(b"0" * 600_000)

    rep_bad = audit_workspace_files(
        bad_dir,
        [
            "settings.gradle.kts",
            "build.gradle.kts",
            "app/build.gradle.kts",
            "gradle.properties",
            "local.properties",
            "app/src/main/AndroidManifest.xml",
            "gradle/wrapper/gradle-wrapper.jar",
        ],
    )
    assert not rep_bad.ok
    joined_err = "\n".join(rep_bad.syntax_errors)
    for token in (
        'missing include(":app")',
        "missing `plugins",
        "isMinifyEnabled",
        "$kotlin_version",
        "resources.excludes +=",
        "material:5.",
        "compose-runtime",
        "not `//`",
        "android.enableR8",
        "ndk.dir",
        "package=...",
        "@mipmap/ic_launcher",
        "@style/Theme.Missing",
        "oversized gradle-wrapper.jar",
    ):
        assert token in joined_err, f"missing audit error for {token!r} in:\n{joined_err}"

    # 3. Clean minimal Android config passes cleanly.
    good_dir = tmp_path / "good_android"
    (good_dir / "app" / "src" / "main").mkdir(parents=True)
    (good_dir / "settings.gradle.kts").write_text('rootProject.name = "Ok"\ninclude(":app")\n', encoding="utf-8")
    (good_dir / "build.gradle.kts").write_text('plugins { id("com.android.application") version "8.5.2" apply false }\n', encoding="utf-8")
    (good_dir / "app" / "build.gradle.kts").write_text(
        'android { buildTypes { release { isMinifyEnabled = false } } }\n'
        'dependencies { implementation("com.google.android.material:material:1.12.0") }\n',
        encoding="utf-8",
    )
    (good_dir / "gradle.properties").write_text("# comment\nandroid.useAndroidX=true\n", encoding="utf-8")
    (good_dir / "local.properties").write_text("sdk.dir=/home/shiv/Android/Sdk\n", encoding="utf-8")
    (good_dir / "app" / "src" / "main" / "AndroidManifest.xml").write_text(
        '<manifest xmlns:android="http://schemas.android.com/apk/res/android"><application android:theme="@android:style/Theme.Material.Light.NoActionBar"/></manifest>\n',
        encoding="utf-8",
    )
    rep_good = audit_workspace_files(
        good_dir,
        [
            "settings.gradle.kts",
            "build.gradle.kts",
            "app/build.gradle.kts",
            "gradle.properties",
            "local.properties",
            "app/src/main/AndroidManifest.xml",
        ],
    )
    assert rep_good.ok, rep_good.format_issues()

    # 4. Stage 4 auto-deletes oversized gradle-wrapper.jar, injects android.md + config issues,
    #    drops gradle-wrapper.jar from ms.files, and preserves last_cmd_receipt on step-limit failure.
    mem = BaymaxMemoryStore(state_root=tmp_path / ".baymax")
    plan = ProjectPlan(
        job_id="android_m4_guard",
        title="Android M4",
        goal="build an android calculator app in kotlin",
        root_dir=str(bad_dir),
        architecture_summary="Kotlin Compose Android",
        milestones=[
            MilestoneSpec(
                id="M4",
                title="Gradle Wrapper & Build",
                goal="Build APK",
                files=["gradle/wrapper/gradle-wrapper.properties", "gradle/wrapper/gradle-wrapper.jar", "app/build/outputs/apk/debug/app-debug.apk"],
                verify_cmd="gradle assembleDebug --no-daemon",
            )
        ],
    )
    reps = sanitize_project_plan(plan)
    assert any("gradle-wrapper.jar" in r for r in reps)
    assert "gradle/wrapper/gradle-wrapper.jar" not in plan.milestones[0].files

    async def _run() -> None:
        app = BaymaxTerminalApp(
            base_url="http://127.0.0.1:19999",
            cwd=bad_dir,
            console=Console(file=io.StringIO(), force_terminal=False, width=120),
            memory_store=mem,
            mode=PermissionMode.YOLO,
        )
        saw_playbook = False
        saw_cfg_issues = False
        saw_aci_in_tool = False

        async def m4_stream(*, model, messages, thinking_level, tools, temperature=None, max_tokens=None):
            nonlocal saw_playbook, saw_cfg_issues, saw_aci_in_tool
            u0 = str(messages[1]["content"])
            saw_playbook = "Verified Domain Playbook (`skills/android.md`)" in u0
            saw_cfg_issues = "[Known Workspace Config Issues" in u0 and 'missing include(":app")' in u0
            if any(m.get("role") == "tool" and "[aci_receipt]" in str(m.get("content") or "") for m in messages):
                saw_aci_in_tool = True
            yield StreamEvent(
                kind="tool_calls",
                tool_calls=[
                    {
                        "id": "rc1",
                        "type": "function",
                        "function": {"name": "run_command", "arguments": json.dumps({"command": "python3 -c 'import sys; sys.exit(2)'"})},
                    }
                ],
            )

        app.client.stream_chat = m4_stream  # type: ignore[method-assign]
        res = await run_project_build(
            plan=plan,
            client=app.client,
            model="baymax_v1_35b",
            memory=mem,
            policy=app.policy,
            governor=app.governor,
            max_steps_per_milestone=2,
        )
        assert not res["ok"]
        assert not (bad_dir / "gradle" / "wrapper" / "gradle-wrapper.jar").exists()
        assert saw_playbook and saw_cfg_issues and saw_aci_in_tool
        assert "Hit step limit (2/2)" in res["error_receipts"]["M4"]
        assert "exit_code: 2" in res["error_receipts"]["M4"]

    asyncio.run(_run())


def test_gradle_compile_model_yield_live_stream_and_direct_precompile(tmp_path: Path) -> None:
    from local_ai.orchestrator import is_heavy_gradle_compile

    assert is_heavy_gradle_compile("./gradlew assembleDebug --no-daemon") is True
    assert is_heavy_gradle_compile("gradle assembleDebug") is True
    assert is_heavy_gradle_compile("gradle compileDebugKotlin") is True
    assert is_heavy_gradle_compile("gradle -v") is False
    assert is_heavy_gradle_compile("gradle wrapper --gradle-version 8.7") is False
    assert is_heavy_gradle_compile("pytest -q") is False

    # Build a clean minimal Android config workspace.
    proj = tmp_path / "android_ok"
    (proj / "app" / "src" / "main").mkdir(parents=True)
    (proj / "settings.gradle.kts").write_text('rootProject.name = "Ok"\ninclude(":app")\n', encoding="utf-8")
    (proj / "build.gradle.kts").write_text('plugins { id("com.android.application") version "8.5.2" apply false }\n', encoding="utf-8")
    (proj / "app" / "build.gradle.kts").write_text(
        'android { buildTypes { release { isMinifyEnabled = false } } }\n'
        'dependencies { implementation("com.google.android.material:material:1.12.0") }\n',
        encoding="utf-8",
    )
    (proj / "gradle.properties").write_text("# comment\nandroid.useAndroidX=true\n", encoding="utf-8")
    (proj / "local.properties").write_text("sdk.dir=/home/shiv/Android/Sdk\n", encoding="utf-8")
    (proj / "app" / "src" / "main" / "AndroidManifest.xml").write_text(
        '<manifest xmlns:android="http://schemas.android.com/apk/res/android"><application android:theme="@android:style/Theme.Material.Light.NoActionBar"/></manifest>\n',
        encoding="utf-8",
    )
    mem = BaymaxMemoryStore(state_root=tmp_path / ".baymax")

    async def _run() -> None:
        buf = io.StringIO()
        app = BaymaxTerminalApp(
            base_url="http://127.0.0.1:19999",
            cwd=proj,
            console=Console(file=buf, force_terminal=False, width=120),
            memory_store=mem,
            mode=PermissionMode.YOLO,
        )
        app.status.online = True
        app.status.model_id = "baymax_v1_35b"

        # 1. _run_gradle_with_model_yield stops model before command, streams live output, and reloads model after.
        events: list[str] = []

        def fake_stop(_paths):
            events.append("stop")
            return {"offline": True}

        def fake_start(**_kw):
            events.append("start")
            return {"status": "ready"}

        async def fake_poll():
            events.append("poll")
            app.status.online = True
            return app.status

        app.poll_server = fake_poll  # type: ignore[method-assign]
        code, out = await app._run_gradle_with_model_yield(
            "echo 'GRADLE_LINE_1' && echo 'GRADLE_LINE_2' && exit 1",
            proj,
            label="M4 Gradle compile",
            kde_ping=False,
            _stop_fn=fake_stop,
            _start_fn=fake_start,
        )
        assert code == 1 and "GRADLE_LINE_1" in out and "GRADLE_LINE_2" in out
        assert events == ["stop", "start", "poll"]
        rendered = buf.getvalue()
        assert "yielding model" in rendered
        assert "GRADLE_LINE_1" in rendered and "GRADLE_LINE_2" in rendered
        assert "FAILED (exit 1)" in rendered
        assert "reloading local model" in rendered

        # 1b. Non-hook path with PYTEST_CURRENT_TEST cleared must NOT raise AttributeError on self.base_url.
        import os

        prev_pytest = os.environ.pop("PYTEST_CURRENT_TEST", None)
        try:
            code_nh, out_nh = await app._run_gradle_with_model_yield(
                "echo 'NO_HOOK_OK'",
                proj,
                label="M4 check",
                kde_ping=False,
            )
        finally:
            if prev_pytest is not None:
                os.environ["PYTEST_CURRENT_TEST"] = prev_pytest
        assert code_nh == 0 and "NO_HOOK_OK" in out_nh

        # 2. Direct pre-compile fast-path Case A: clean configs + passing runner completes M4 with 0 LLM calls.
        plan_ok = ProjectPlan(
            job_id="m4_fast_ok",
            title="Fast APK",
            goal="build an android calculator app",
            root_dir=str(proj),
            architecture_summary="Kotlin Compose",
            milestones=[
                MilestoneSpec(
                    id="M4",
                    title="Build APK",
                    goal="Compile",
                    files=["app/build/outputs/apk/debug/app-debug.apk"],
                    verify_cmd="./gradlew assembleDebug --no-daemon",
                )
            ],
        )
        llm_ok_calls = 0

        async def should_not_call(**_kw):
            nonlocal llm_ok_calls
            llm_ok_calls += 1
            if False:
                yield StreamEvent(kind="content", text="")

        async def fake_runner_ok(cmd: str, cwd: Path, label: str, kde_ping: bool):
            apk = cwd / "app" / "build" / "outputs" / "apk" / "debug" / "app-debug.apk"
            apk.parent.mkdir(parents=True, exist_ok=True)
            apk.write_bytes(b"apk-bytes")
            return 0, "BUILD SUCCESSFUL in 1s"

        app.client.stream_chat = should_not_call  # type: ignore[method-assign]
        res_ok = await run_project_build(
            plan=plan_ok,
            client=app.client,
            model="baymax_v1_35b",
            memory=mem,
            policy=app.policy,
            governor=app.governor,
            heavy_cmd_runner=fake_runner_ok,
        )
        assert res_ok["ok"] is True and llm_ok_calls == 0

        # 3. Direct pre-compile fast-path Case B: failing runner injects [Direct Gradle Compile Failed] + [aci_receipt].
        plan_fail = ProjectPlan(
            job_id="m4_fast_fail",
            title="Fail APK",
            goal="build an android calculator app",
            root_dir=str(proj),
            architecture_summary="Kotlin Compose",
            milestones=[
                MilestoneSpec(
                    id="M4",
                    title="Build APK",
                    goal="Compile",
                    files=["app/build/outputs/apk/debug/app-debug.apk"],
                    verify_cmd="./gradlew assembleDebug --no-daemon",
                )
            ],
        )
        saw_direct_err = False

        async def fake_runner_fail(cmd: str, cwd: Path, label: str, kde_ping: bool):
            return 1, "e: file:///tmp/MainActivity.kt:12:5 Unresolved reference: Foo\nBUILD FAILED"

        async def fix_stream(*, model, messages, thinking_level, tools, temperature=None, max_tokens=None):
            nonlocal saw_direct_err
            u0 = str(messages[1]["content"])
            saw_direct_err = (
                "[Direct Gradle Compile Failed (exit 1)" in u0
                and "[aci_receipt]" in u0
                and "MainActivity.kt:12" in u0
            )
            yield StreamEvent(kind="content", text="Stopping for inspection.")

        app.client.stream_chat = fix_stream  # type: ignore[method-assign]
        res_fail = await run_project_build(
            plan=plan_fail,
            client=app.client,
            model="baymax_v1_35b",
            memory=mem,
            policy=app.policy,
            governor=app.governor,
            heavy_cmd_runner=fake_runner_fail,
            max_steps_per_milestone=1,
        )
        assert not res_fail["ok"] and saw_direct_err is True

    asyncio.run(_run())


def test_static_codebase_no_unbound_names_or_missing_attrs() -> None:
    import ast
    import builtins
    import inspect
    import local_ai.engine as eng_mod
    import local_ai.jobs as jobs_mod
    import local_ai.workspaces as ws_mod
    from local_ai.client import BaymaxClient, ServerStatus
    from local_ai.harness import LoadGovernor
    from local_ai.memory import BaymaxMemoryStore
    from local_ai.permissions import ToolAccessPolicy
    from local_ai.tools import FileUndoStack

    src_dir = Path(__file__).resolve().parents[1] / "src" / "local_ai"
    assert hasattr(eng_mod, "engine_status_snapshot")
    app_txt = (src_dir / "app.py").read_text(encoding="utf-8")
    cli_txt = (src_dir / "cli.py").read_text(encoding="utf-8")
    assert "engine_status_snapshot" in app_txt.split("class ")[0]
    assert "ColibriClient(" not in cli_txt

    # Verify zero broken relative imports across src/local_ai/*.py.
    for pyf in sorted(src_dir.glob("*.py")):
        tree = ast.parse(pyf.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.level == 1 and node.module:
                try:
                    mod = __import__(f"local_ai.{node.module}", fromlist=["*"])
                except ModuleNotFoundError:
                    continue
                for alias in node.names:
                    if alias.name != "*":
                        assert hasattr(mod, alias.name), f"{pyf.name}:{node.lineno} bad import {node.module}.{alias.name}"

    # Verify zero missing self.<subobj>.<attr> reads on core app sub-objects.
    def _attrs_of(cls: type) -> set[str]:
        s = set(dir(cls))
        sf = inspect.getsourcefile(cls)
        if sf:
            t = ast.parse(Path(sf).read_text(encoding="utf-8"))
            for n in ast.walk(t):
                if isinstance(n, ast.ClassDef) and n.name == cls.__name__:
                    for sub in ast.walk(n):
                        if (
                            isinstance(sub, ast.Attribute)
                            and isinstance(sub.value, ast.Name)
                            and sub.value.id == "self"
                            and isinstance(sub.ctx, ast.Store)
                        ):
                            s.add(sub.attr)
                        elif (
                            isinstance(sub, ast.AnnAssign)
                            and isinstance(sub.target, ast.Attribute)
                            and isinstance(sub.target.value, ast.Name)
                            and sub.target.value.id == "self"
                        ):
                            s.add(sub.target.attr)
                        elif isinstance(sub, ast.AnnAssign) and isinstance(sub.target, ast.Name):
                            s.add(sub.target.id)
        return s

    known = {
        "client": _attrs_of(BaymaxClient),
        "status": _attrs_of(ServerStatus),
        "memory": _attrs_of(BaymaxMemoryStore),
        "policy": _attrs_of(ToolAccessPolicy),
        "governor": _attrs_of(LoadGovernor),
        "engine_paths": _attrs_of(eng_mod.EnginePaths),
        "undo_stack": _attrs_of(FileUndoStack),
    }
    for pyf in sorted(src_dir.glob("*.py")):
        tree = ast.parse(pyf.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Attribute)
                and isinstance(node.ctx, ast.Load)
                and isinstance(node.value, ast.Attribute)
                and isinstance(node.value.value, ast.Name)
                and node.value.value.id == "self"
                and node.value.attr in known
            ):
                assert node.attr in known[node.value.attr], (
                    f"{pyf.name}:{node.lineno} missing self.{node.value.attr}.{node.attr}"
                )
    del builtins, jobs_mod, ws_mod


def test_aci_multi_file_kotlin_gradle_diagnostics_not_misclassified_as_test_failure() -> None:
    from local_ai.aci import build_error_receipt, extract_compiler_diagnostics, format_error_receipt
    from local_ai.tools import TOOL_SCHEMAS

    assert len(TOOL_SCHEMAS) == 31
    assert len(json.dumps(TOOL_SCHEMAS)) < 9600

    overload_wall = "None of the following candidates is applicable:\nOutlinedTextField(" + "param: Int = ..., " * 120 + "): Unit"
    gradle_log = "\n".join(
        [
            "> Task :app:compileDebugKotlin FAILED",
            "e: file:///tmp/calc/app/src/main/java/com/baymax/calc/CalcViewModel.kt:130:44 Unresolved reference 'Type'.",
            "e: file:///tmp/calc/app/src/main/java/com/baymax/calc/data/HistoryDatabase.kt:13:1 Class 'HistoryDatabase' is not abstract.",
            "e: file:///tmp/calc/app/src/main/java/com/baymax/calc/ui/CalculatorScreen.kt:116:9 " + overload_wall,
            "e: file:///tmp/calc/app/src/main/java/com/baymax/calc/ui/HistoryScreen.kt:199:17 Unresolved reference 'Filled'.",
            "e: file:///tmp/calc/app/src/main/java/com/baymax/calc/ui/theme/Theme.kt:157:60 Unresolved reference 'colorScheme'.",
            "FAILURE: Build failed with an exception.",
            "* What went wrong:",
            "Execution failed for task ':app:compileDebugKotlin'.",
            "BUILD FAILED in 10s",
        ]
    )
    rec = build_error_receipt("run_command", gradle_log, exit_code=1)
    assert rec["error_type"] != "test_failure"
    assert rec["error_type"] in ("unresolved_ref", "build_failure")
    assert "FAILURE: Build failed" not in rec["headline"]
    for name in ("CalcViewModel.kt", "HistoryDatabase.kt", "CalculatorScreen.kt", "HistoryScreen.kt", "Theme.kt"):
        assert any(name in loc for loc in rec["locations"]), f"missing {name} in {rec['locations']}"

    diag = extract_compiler_diagnostics(gradle_log, max_chars=4200)
    assert "[diagnostics_summary]" in diag
    for name in ("CalcViewModel.kt", "HistoryDatabase.kt", "CalculatorScreen.kt", "HistoryScreen.kt", "Theme.kt"):
        assert name in diag
    assert "FAILURE: Build failed" not in format_error_receipt(rec)


def test_edit_file_replace_all_line_hints_and_closest_excerpt(tmp_path: Path) -> None:
    from local_ai.tools import _record_file_state, execute_tool

    target = tmp_path / "sample.kt"
    target.write_text(
        "val a = Token.Type.OPERATOR\n"
        "val b = Token.Type.OPERATOR\n"
        "val c = Token.Type.OPERATOR\n"
        "val d = 42\n",
        encoding="utf-8",
    )
    fstate: dict[Path, tuple[int, int]] = {}
    _record_file_state(target, fstate)

    async def _run() -> None:
        # Ambiguous match reports exact line numbers + replace_all=true hint.
        res_amb = await execute_tool(
            "edit_file",
            {"path": str(target), "target": "Token.Type.OPERATOR", "replacement": "TokenType.OPERATOR"},
            tmp_path,
            file_state=fstate,
        )
        assert not res_amb.ok
        assert "lines 1, 2, 3" in res_amb.output
        assert "replace_all=true" in res_amb.output

        # replace_all=True replaces all 3 matches cleanly.
        res_all = await execute_tool(
            "edit_file",
            {"path": str(target), "target": "Token.Type.OPERATOR", "replacement": "TokenType.OPERATOR", "replace_all": True},
            tmp_path,
            file_state=fstate,
        )
        assert res_all.ok
        assert target.read_text(encoding="utf-8").count("TokenType.OPERATOR") == 3

        # Missing snippet returns numbered closest-line excerpt.
        res_miss = await execute_tool(
            "edit_file",
            {"path": str(target), "target": "val d = 999", "replacement": "val d = 100"},
            tmp_path,
            file_state=fstate,
        )
        assert not res_miss.ok
        assert "Closest lines in file:" in res_miss.output
        assert "4: val d = 42" in res_miss.output

        # Trailing-whitespace normalization matches cleanly.
        target.write_text("val x = 1   \nval y = 2\n", encoding="utf-8")
        _record_file_state(target, fstate)
        res_ws = await execute_tool(
            "edit_file",
            {"path": str(target), "target": "val x = 1\nval y = 2", "replacement": "val x = 10\nval y = 20"},
            tmp_path,
            file_state=fstate,
        )
        assert res_ws.ok
        assert "val x = 10" in target.read_text(encoding="utf-8")

    asyncio.run(_run())


def test_kotlin_compose_room_static_audit_and_post_edit_lint(tmp_path: Path) -> None:
    from local_ai.orchestrator import SKILLS_DIR, audit_workspace_files
    from local_ai.tools import _post_edit_syntax_note

    android_txt = (SKILLS_DIR / "android.md").read_text(encoding="utf-8")
    assert len(android_txt) < 4000

    bad_db = tmp_path / "HistoryDatabase.kt"
    bad_db.write_text("class HistoryDatabase : RoomDatabase() {}\n", encoding="utf-8")
    bad_dao = tmp_path / "HistoryDao.kt"
    bad_dao.write_text("@Dao\ninterface HistoryDao { suspend fun clear(): Void }\n", encoding="utf-8")
    bad_ui = tmp_path / "BadScreen.kt"
    bad_ui.write_text(
        "import androidx.compose.ui.toolkit.preview.Preview\n"
        "import androidx.compose.foundation.reversing\n"
        "fun ui() {\n"
        "  Filled tonal button\n"
        "  Row(horizontalAlignment = Alignment.End) {}\n"
        "  OutlinedTextField(placeholder = Text(\"x\"))\n"
        "  MaterialTheme(color = cs) {}\n"
        "  if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.VANILLA) {}\n"
        "  lightColorScheme(onSuccess = Color.White)\n"
        "}\n",
        encoding="utf-8",
    )
    bad_xml = tmp_path / "bad.xml"
    bad_xml.write_text("<resources><string name='a'>unclosed</resources>", encoding="utf-8")

    rep = audit_workspace_files(tmp_path, ["HistoryDatabase.kt", "HistoryDao.kt", "BadScreen.kt", "bad.xml"])
    assert not rep.ok
    joined = "\n".join(rep.syntax_errors)
    for needle in (
        "@Database",
        "abstract class",
        "never Void",
        "uncommented prose line",
        "androidx.compose.ui.toolkit.",
        "androidx.compose.foundation.reversing",
        "Row uses `horizontalArrangement`",
        "OutlinedTextField/TextField placeholder/label",
        "colorScheme = ...",
        "VERSION_CODES.VANILLA",
        "no success/warning/info parameters",
        "malformed XML",
    ):
        assert needle in joined, f"missing `{needle}` in:\n{joined}"

    note = _post_edit_syntax_note(bad_db, bad_db.read_text(encoding="utf-8"))
    assert "lint WARNING" in note and "@Database" in note

    good_kt = tmp_path / "Good.kt"
    good_kt.write_text(
        "@Database(entities = [HistoryEntity::class], version = 1, exportSchema = false)\n"
        "abstract class GoodDb : RoomDatabase() {\n"
        "    abstract fun dao(): HistoryDao\n"
        "}\n"
        "@Dao\ninterface HistoryDao { suspend fun clear() }\n",
        encoding="utf-8",
    )
    assert audit_workspace_files(tmp_path, ["Good.kt"]).ok

    # WindowState (from any package) and Modifier.weight(...) outside RowScope/ColumnScope must be caught.
    ws_kt = tmp_path / "WsTheme.kt"
    ws_kt.write_text(
        "import androidx.activity.compose.WindowState\n"
        "@Composable\nfun AppTheme(windowState: WindowState = WindowState()) {}\n",
        encoding="utf-8",
    )
    wt_kt = tmp_path / "BadWeight.kt"
    wt_kt.write_text(
        "@Composable\nprivate fun KeypadButton() {\n"
        "    Button(modifier = Modifier\n        .weight(1f)) {}\n"
        "}\n",
        encoding="utf-8",
    )
    rep_ww = audit_workspace_files(tmp_path, ["WsTheme.kt", "BadWeight.kt"])
    assert not rep_ww.ok
    joined_ww = "\n".join(rep_ww.syntax_errors)
    assert "no WindowState class" in joined_ww
    assert "requires RowScope/ColumnScope" in joined_ww

    good_scope = tmp_path / "GoodScope.kt"
    good_scope.write_text(
        "@Composable\nprivate fun RowScope.KeypadButton() {\n"
        "    Button(modifier = Modifier.weight(1f)) {}\n"
        "}\n"
        "@Composable\nfun Screen() {\n"
        "    Row { Button(modifier = Modifier.weight(1f)) {} }\n"
        "}\n",
        encoding="utf-8",
    )
    assert audit_workspace_files(tmp_path, ["GoodScope.kt"]).ok


def test_stage4_heavy_gradle_no_edit_thrash_no_double_resume_compile_and_preseeds_broken_files(tmp_path: Path) -> None:
    proj = tmp_path / "android_m4_resume"
    (proj / "app" / "src" / "main" / "java" / "com" / "baymax" / "calc").mkdir(parents=True)
    (proj / "gradle" / "wrapper").mkdir(parents=True)
    (proj / "settings.gradle.kts").write_text('rootProject.name = "Ok"\ninclude(":app")\n', encoding="utf-8")
    (proj / "build.gradle.kts").write_text('plugins { id("com.android.application") version "8.5.2" apply false }\n', encoding="utf-8")
    (proj / "app" / "build.gradle.kts").write_text(
        'android { buildTypes { release { isMinifyEnabled = false } } }\n'
        'dependencies { implementation("com.google.android.material:material:1.12.0") }\n',
        encoding="utf-8",
    )
    (proj / "gradle.properties").write_text("android.useAndroidX=true\n", encoding="utf-8")
    (proj / "local.properties").write_text("sdk.dir=/home/shiv/Android/Sdk\n", encoding="utf-8")
    (proj / "app" / "src" / "main" / "AndroidManifest.xml").write_text(
        '<manifest xmlns:android="http://schemas.android.com/apk/res/android"><application android:theme="@android:style/Theme.Material.Light.NoActionBar"/></manifest>\n',
        encoding="utf-8",
    )
    (proj / "gradle" / "wrapper" / "gradle-wrapper.properties").write_text(
        "distributionUrl=https\\://services.gradle.org/distributions/gradle-8.7-bin.zip\n",
        encoding="utf-8",
    )
    vm_rel = "app/src/main/java/com/baymax/calc/CalcViewModel.kt"
    db_rel = "app/src/main/java/com/baymax/calc/HistoryDatabase.kt"
    (proj / vm_rel).write_text("val t1 = Token.Type.OPERATOR\nval t2 = Token.Type.OPERATOR\n", encoding="utf-8")
    (proj / db_rel).write_text("fun bad() { val x = BrokenRef }\n", encoding="utf-8")

    mem = BaymaxMemoryStore(state_root=tmp_path / ".baymax")

    async def _run() -> None:
        app = BaymaxTerminalApp(
            base_url="http://127.0.0.1:19999",
            cwd=proj,
            console=Console(file=io.StringIO(), force_terminal=False, width=120),
            memory_store=mem,
            mode=PermissionMode.YOLO,
        )
        app.status.online = True
        app.status.model_id = "baymax_v1_35b"

        plan = ProjectPlan(
            job_id="m4_no_thrash",
            title="No Thrash",
            goal="build an android calculator app",
            root_dir=str(proj),
            architecture_summary="Kotlin Compose",
            milestones=[
                MilestoneSpec(
                    id="M4",
                    title="Gradle Build",
                    goal="Compile debug APK",
                    files=["gradle/wrapper/gradle-wrapper.properties", "app/build/outputs/apk/debug/app-debug.apk"],
                    verify_cmd="./gradlew assembleDebug --no-daemon",
                    status="failed",
                )
            ],
        )

        runner_calls = 0

        async def fake_gradle(cmd: str, cwd: Path, label: str, kde_ping: bool):
            nonlocal runner_calls
            runner_calls += 1
            if runner_calls == 1:
                return (
                    1,
                    f"e: file://{cwd / vm_rel}:1:10 Unresolved reference 'Type'.\n"
                    f"e: file://{cwd / db_rel}:1:21 Unresolved reference 'BrokenRef'.\n"
                    "FAILURE: Build failed with an exception.",
                )
            apk = cwd / "app" / "build" / "outputs" / "apk" / "debug" / "app-debug.apk"
            apk.parent.mkdir(parents=True, exist_ok=True)
            apk.write_bytes(b"apk-bytes")
            return 0, "BUILD SUCCESSFUL in 1s"

        step = 0
        seen_calls: list[dict[str, object]] = []

        async def fix_stream(*, model, messages, thinking_level, tools, temperature=None, max_tokens=None):
            nonlocal step
            step += 1
            seen_calls.append(
                {
                    "thinking_level": thinking_level,
                    "n_tools": len(tools or []),
                    "user_len": len(str(messages[1]["content"])),
                    "user_txt": str(messages[1]["content"]),
                }
            )
            assert thinking_level == "off", f"Expected thinking_level='off' for per-file repair, got {thinking_level}"
            assert len(tools or []) == 3, f"Expected 3 repair tools, got {len(tools or [])}"
            assert len(str(messages[1]["content"])) < 3000
            if step == 1:
                # Dependency-first ordering: HistoryDatabase.kt (data) comes BEFORE CalcViewModel.kt (viewmodel).
                assert runner_calls == 1
                assert "HistoryDatabase.kt" in str(messages[1]["content"])
                assert "CalcViewModel.kt" not in str(messages[1]["content"])
                yield StreamEvent(
                    kind="tool_calls",
                    tool_calls=[
                        {
                            "id": "e1",
                            "type": "function",
                            "function": {
                                "name": "edit_file",
                                "arguments": json.dumps(
                                    {"path": db_rel, "target": "BrokenRef", "replacement": "Unit"}
                                ),
                            },
                        }
                    ],
                )
            elif step == 2:
                # Intermediate per-file repair must NOT trigger heavy_cmd_runner!
                assert runner_calls == 1, f"Gradle thrashed after step 1 edit! runner_calls={runner_calls}"
                assert "CalcViewModel.kt" in str(messages[1]["content"])
                # Pre-seeded file_state must allow direct edit_file(..., replace_all=True) with NO prior read_file.
                yield StreamEvent(
                    kind="tool_calls",
                    tool_calls=[
                        {
                            "id": "e2",
                            "type": "function",
                            "function": {
                                "name": "edit_file",
                                "arguments": json.dumps(
                                    {"path": vm_rel, "target": "Token.Type.OPERATOR", "replacement": "TokenType.OPERATOR", "replace_all": True}
                                ),
                            },
                        }
                    ],
                )
            else:
                yield StreamEvent(kind="content", text="done")

        app.client.stream_chat = fix_stream  # type: ignore[method-assign]
        res = await run_project_build(
            plan=plan,
            client=app.client,
            model="baymax_v1_35b",
            memory=mem,
            policy=app.policy,
            governor=app.governor,
            file_state=app.file_state,
            heavy_cmd_runner=fake_gradle,
        )
        assert res["ok"] is True
        assert runner_calls == 2, f"Expected exactly 2 Gradle runs (1 diagnostic + 1 auto re-compile), got {runner_calls}"
        assert step == 2, f"Expected exactly 2 isolated per-file repair calls, got {step}"

    asyncio.run(_run())


def test_stage4_uses_lean_tool_schemas_and_dependency_ordered_file_repair(tmp_path: Path) -> None:
    from local_ai.orchestrator import (
        CalibrationReport,
        _REPAIR_TOOL_SCHEMAS,
        _STAGE4_TOOL_SCHEMAS,
        _group_compiler_errors_by_file,
    )

    assert len(_STAGE4_TOOL_SCHEMAS) == 8
    assert len(json.dumps(_STAGE4_TOOL_SCHEMAS)) < 2400
    assert len(_REPAIR_TOOL_SCHEMAS) == 3
    assert len(json.dumps(_REPAIR_TOOL_SCHEMAS)) < 1200

    root = tmp_path / "dep_order"
    files = [
        "app/src/main/java/com/baymax/calc/data/HistoryDao.kt",
        "app/src/main/java/com/baymax/calc/data/HistoryDatabase.kt",
        "app/src/main/java/com/baymax/calc/ui/theme/Theme.kt",
        "app/src/main/java/com/baymax/calc/CalcViewModel.kt",
        "app/src/main/java/com/baymax/calc/ui/CalculatorScreen.kt",
    ]
    for rel in files:
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("// stub\n", encoding="utf-8")

    overload_wall = "None of the following candidates is applicable: " + ("arg: Int = ..., " * 120)
    raw = "\n".join(
        [
            f"e: file://{root / files[4]}:12:5 {overload_wall}",
            f"e: file://{root / files[3]}:10:5 Unresolved reference 'Type'.",
            f"e: file://{root / files[2]}:8:5 Unresolved reference 'VANILLA'.",
            f"e: file://{root / files[1]}:4:1 Class 'HistoryDatabase' is not abstract.",
        ]
    )
    static_rep = CalibrationReport(
        ok=False,
        files_checked=5,
        syntax_errors=[f"{files[0]}:3: Kotlin Room @Dao methods must return Unit (omit `: Void`)"],
    )
    grouped = _group_compiler_errors_by_file(raw, root, static_rep)
    ordered_names = [fp.name for fp, _lns, _errs in grouped]
    assert ordered_names == [
        "HistoryDao.kt",
        "HistoryDatabase.kt",
        "Theme.kt",
        "CalcViewModel.kt",
        "CalculatorScreen.kt",
    ]
    screen_errs = grouped[-1][2]
    assert all(len(e) <= 215 for e in screen_errs)


def test_stage4_per_file_repair_runs_round_3_and_converges_to_apk(tmp_path: Path) -> None:
    proj = tmp_path / "android_round3"
    (proj / "app" / "src" / "main" / "java" / "com" / "baymax" / "calc").mkdir(parents=True)
    (proj / "gradle" / "wrapper").mkdir(parents=True)
    (proj / "settings.gradle.kts").write_text('rootProject.name = "Ok"\ninclude(":app")\n', encoding="utf-8")
    (proj / "build.gradle.kts").write_text('plugins { id("com.android.application") version "8.5.2" apply false }\n', encoding="utf-8")
    (proj / "app" / "build.gradle.kts").write_text(
        'android { buildTypes { release { isMinifyEnabled = false } } }\n'
        'dependencies { implementation("com.google.android.material:material:1.12.0") }\n',
        encoding="utf-8",
    )
    (proj / "gradle.properties").write_text("android.useAndroidX=true\n", encoding="utf-8")
    (proj / "local.properties").write_text("sdk.dir=/home/shiv/Android/Sdk\n", encoding="utf-8")
    (proj / "app" / "src" / "main" / "AndroidManifest.xml").write_text(
        '<manifest xmlns:android="http://schemas.android.com/apk/res/android"><application android:theme="@android:style/Theme.Material.Light.NoActionBar"/></manifest>\n',
        encoding="utf-8",
    )
    (proj / "gradle" / "wrapper" / "gradle-wrapper.properties").write_text(
        "distributionUrl=https\\://services.gradle.org/distributions/gradle-8.7-bin.zip\n",
        encoding="utf-8",
    )
    f1_rel = "app/src/main/java/com/baymax/calc/Theme.kt"
    f2_rel = "app/src/main/java/com/baymax/calc/CalculatorScreen.kt"
    (proj / f1_rel).write_text("val a = Err1\n", encoding="utf-8")
    (proj / f2_rel).write_text("val b = Err2\n", encoding="utf-8")
    mem = BaymaxMemoryStore(state_root=tmp_path / ".baymax")

    async def _run() -> None:
        app = BaymaxTerminalApp(
            base_url="http://127.0.0.1:19999",
            cwd=proj,
            console=Console(file=io.StringIO(), force_terminal=False, width=120),
            memory_store=mem,
            mode=PermissionMode.YOLO,
        )
        plan = ProjectPlan(
            job_id="m4_round3",
            title="Round 3 Converge",
            goal="build an android calculator app",
            root_dir=str(proj),
            architecture_summary="Kotlin Compose",
            milestones=[
                MilestoneSpec(
                    id="M4",
                    title="Gradle Build",
                    goal="Compile debug APK",
                    files=["gradle/wrapper/gradle-wrapper.properties", "app/build/outputs/apk/debug/app-debug.apk"],
                    verify_cmd="./gradlew assembleDebug --no-daemon",
                    status="failed",
                )
            ],
        )
        runner_calls = 0

        async def fake_gradle(cmd: str, cwd: Path, label: str, kde_ping: bool):
            nonlocal runner_calls
            runner_calls += 1
            if runner_calls == 1:
                return 1, f"e: file://{cwd / f1_rel}:1:9 Unresolved reference 'Err1'.\ne: file://{cwd / f2_rel}:1:9 Unresolved reference 'Err2'."
            if runner_calls == 2:
                return 1, f"e: file://{cwd / f2_rel}:1:9 Unresolved reference 'Err2'."
            if runner_calls == 3:
                return 1, f"e: file://{cwd / f2_rel}:1:9 Unresolved reference 'Err3'."
            apk = cwd / "app" / "build" / "outputs" / "apk" / "debug" / "app-debug.apk"
            apk.parent.mkdir(parents=True, exist_ok=True)
            apk.write_bytes(b"apk-bytes")
            return 0, "BUILD SUCCESSFUL"

        call_idx = 0

        async def repair_stream(*, model, messages, thinking_level, tools, temperature=None, max_tokens=None):
            nonlocal call_idx
            call_idx += 1
            assert thinking_level == "off" and len(tools or []) == 3
            if call_idx == 1:
                yield StreamEvent(kind="tool_calls", tool_calls=[{"id": "c1", "type": "function", "function": {"name": "edit_file", "arguments": json.dumps({"path": f1_rel, "target": "Err1", "replacement": "1"})}}])
            elif call_idx == 2:
                yield StreamEvent(kind="tool_calls", tool_calls=[{"id": "c2", "type": "function", "function": {"name": "edit_file", "arguments": json.dumps({"path": f2_rel, "target": "Err2", "replacement": "Err3"})}}])
            elif call_idx == 3:
                yield StreamEvent(kind="tool_calls", tool_calls=[{"id": "c3", "type": "function", "function": {"name": "edit_file", "arguments": json.dumps({"path": f2_rel, "target": "Err3", "replacement": "2"})}}])
            else:
                yield StreamEvent(kind="tool_calls", tool_calls=[{"id": "c4", "type": "function", "function": {"name": "edit_file", "arguments": json.dumps({"path": f2_rel, "target": "2", "replacement": "2"})}}])

        app.client.stream_chat = repair_stream  # type: ignore[method-assign]
        res = await run_project_build(
            plan=plan,
            client=app.client,
            model="baymax_v1_35b",
            memory=mem,
            policy=app.policy,
            governor=app.governor,
            file_state=app.file_state,
            heavy_cmd_runner=fake_gradle,
        )
        assert res["ok"] is True
        assert runner_calls == 4

    asyncio.run(_run())






