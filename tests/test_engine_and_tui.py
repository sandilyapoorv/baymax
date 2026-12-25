"""Unit tests for Baymax ♥ hardware topology, custom 12.5G qwen36 engine, tools, memory, and inline UI."""

from __future__ import annotations

import asyncio
import io
from pathlib import Path

import pytest
from rich.console import Console

from local_ai.app import ACCENT_HEX, BRAND_NAME, AgentTUI, BaymaxTerminalApp, DiviTerminalApp, build_request_messages, compact_history
from local_ai.cli import build_parser
from local_ai.client import THINKING_LEVELS, StreamEvent, build_chat_payload
from local_ai.engine import (
    BAYMAX_MODEL_BYTES,
    PROFILES,
    EnginePaths,
    _download_with_rich_progress,
    apply_and_build_native,
    build_engine_env,
    build_serve_command,
    model_status_snapshot,
    resolve_profile,
    resolve_runtime,
    set_active_model,
)
from local_ai.hardware import discover_topology, format_cpu_list, parse_cpu_list
from local_ai.internet import parse_ddg_lite, sanitize_search_query
from local_ai.memory import BaymaxMemoryStore
from local_ai.permissions import PermissionMode, ToolAccessPolicy
from local_ai.tools import TOOL_SCHEMAS, execute_tool, preview_tool_call


def _write_fake_hybrid_sysfs(tmp_path: Path) -> tuple[Path, Path, Path]:
    sysfs = tmp_path / "sys"
    proc = tmp_path / "proc"
    (sysfs / "devices" / "cpu_core").mkdir(parents=True)
    (sysfs / "devices" / "cpu_atom").mkdir(parents=True)
    (sysfs / "devices" / "cpu_core" / "cpus").write_text("0-7\n", encoding="utf-8")
    (sysfs / "devices" / "cpu_atom" / "cpus").write_text("8-11\n", encoding="utf-8")

    for cpu, sib in [(0, "0-1"), (1, "0-1"), (2, "2-3"), (3, "2-3"), (4, "4-5"), (5, "4-5"), (6, "6-7"), (7, "6-7")]:
        topo = sysfs / "devices" / "system" / "cpu" / f"cpu{cpu}" / "topology"
        topo.mkdir(parents=True)
        (topo / "thread_siblings_list").write_text(sib + "\n", encoding="utf-8")

    (sysfs / "firmware" / "acpi").mkdir(parents=True)
    (sysfs / "firmware" / "acpi" / "platform_profile").write_text("performance\n", encoding="utf-8")
    (sysfs / "devices" / "system" / "cpu" / "intel_pstate").mkdir(parents=True)
    (sysfs / "devices" / "system" / "cpu" / "intel_pstate" / "no_turbo").write_text("0\n", encoding="utf-8")
    (sysfs / "block" / "nvme0n1" / "device").mkdir(parents=True)
    (sysfs / "block" / "nvme0n1" / "device" / "model").write_text("SKHynix_NVMe\n", encoding="utf-8")

    proc.mkdir(parents=True)
    (proc / "cpuinfo").write_text(
        "model name\t: Intel(R) Core(TM) 5 210H\nflags\t\t: avx2 fma avx_vnni\n",
        encoding="utf-8",
    )
    (proc / "meminfo").write_text(
        "MemTotal:       16044244 kB\nMemFree:         2000000 kB\nMemAvailable:   12000000 kB\n",
        encoding="utf-8",
    )
    vk_hdr = tmp_path / "missing_vulkan.h"
    return sysfs, proc, vk_hdr


def test_cpu_list_roundtrip() -> None:
    assert parse_cpu_list("0-3,8-11") == (0, 1, 2, 3, 8, 9, 10, 11)
    assert format_cpu_list((8, 9, 10, 11)) == "8-11"
    assert format_cpu_list((0, 2, 3, 4)) == "0,2-4"


def test_hybrid_topology_discovery(tmp_path: Path) -> None:
    sysfs, proc, vk_hdr = _write_fake_hybrid_sysfs(tmp_path)
    topo = discover_topology(sysfs_root=sysfs, proc_root=proc, vulkan_header_path=vk_hdr)

    assert topo.is_hybrid is True
    assert topo.p_core_cpus == (0, 1, 2, 3, 4, 5, 6, 7)
    assert topo.e_core_cpus == (8, 9, 10, 11)
    assert topo.p_core_places == ((0, 1), (2, 3), (4, 5), (6, 7))
    assert topo.omp_places_spec == "{0,1},{2,3},{4,5},{6,7}"
    assert topo.p_core_count == 4
    assert topo.e_core_count == 4
    assert topo.has_avx_vnni is True
    assert topo.platform_profile == "performance"
    assert topo.no_turbo == 0
    assert topo.nvme_model == "SKHynix_NVMe"


def test_engine_profiles_commands_and_env(tmp_path: Path) -> None:
    sysfs, proc, vk_hdr = _write_fake_hybrid_sysfs(tmp_path)
    topo = discover_topology(sysfs_root=sysfs, proc_root=proc, vulkan_header_path=vk_hdr)

    paths = EnginePaths.discover(root=tmp_path)
    launcher = tmp_path / "colibri" / "c" / "coli"
    baymax_cmd = build_serve_command(resolve_profile("baymax"), paths, launcher)
    assert "--cap" in baymax_cmd and "0" in baymax_cmd
    assert "--ctx" in baymax_cmd and "65536" in baymax_cmd
    assert "--gpu" in baymax_cmd and "none" in baymax_cmd

    lean_cmd = build_serve_command(resolve_profile("lean"), paths, launcher)
    assert "--cap" in lean_cmd and "0" in lean_cmd
    assert "--ctx" in lean_cmd and "16384" in lean_cmd

    with pytest.raises(ValueError):
        resolve_profile("unknown_profile")

    fallback_env = build_engine_env(
        PROFILES["lean"],
        topo,
        is_custom_native=False,
        paths=paths,
        base_env={"PATH": "/usr/bin", "Q36_CPU_SEGMENT": "1", "Q36_DIRECT": "1"},
    )
    assert fallback_env["COLI_VULKAN"] == "0"
    assert fallback_env["OMP_NUM_THREADS"] == "8"
    assert fallback_env["RAM_GB"] == "9.5"
    assert fallback_env["COLI_PREFIX_STORE"] == "0"
    assert fallback_env["COLI_LOOKUP"] == "0"
    assert fallback_env["Q36_MTP"] == "0"
    assert "Q36_CPU_SEGMENT" not in fallback_env
    assert "Q36_DIRECT" not in fallback_env

    native_env = build_engine_env(
        PROFILES["baymax"],
        topo,
        is_custom_native=True,
        paths=paths,
        base_env={"PATH": "/usr/bin", "OMP_PLACES": "{0,1}"},
    )
    assert "OMP_PLACES" not in native_env
    assert "OMP_PROC_BIND" not in native_env
    assert native_env["RAM_GB"] == "12.5"
    assert native_env["Q36_DIRECT"] == "1"
    assert native_env["Q36_EVICT"] == "freq"
    assert native_env["HOT"] == "24"
    assert native_env["PILOT"] == "0"
    assert native_env["PILOT_THREADS"] == "4"
    assert native_env["PF_CHUNK"] == "16"
    assert native_env["Q36_MISS_DROP_W"] == "0.00"
    assert native_env["Q36_MISS_MIN_KEEP"] == "4"
    assert native_env["Q36_HYBRID_CORES"] == "2"
    assert native_env["Q36_MTP_TOPK"] == "4"
    assert native_env["Q36_MTP_WIN"] == "2048"
    assert native_env["Q36_CPU_SEGMENT"] == "1"
    assert native_env["Q36_KV"] == "q8"
    assert native_env["Q36_MAXT"] == "65536"
    assert fallback_env["Q36_KV"] == "f16"
    assert native_env["Q36_MTP"] == "1"
    assert native_env["Q36_MTP_DRAFTS"] == "3"
    assert "Q36_MTP_PMIN" not in native_env
    assert native_env["Q36_MTP_VOCAB"] == "16000"
    assert native_env["COLI_LOOKUP"] == "1"
    assert native_env["COLI_LOOKUP_DRAFTS"] == "5"
    assert native_env["OMP_NUM_THREADS"] == "8"
    assert native_env["COLI_NO_OMP_TUNE"] == "1"
    assert native_env["Q36_LAYER_CAPS_FILE"].endswith(".baymax_layer_caps.txt")
    assert "Q36_LAYER_CAPS_FILE" not in fallback_env
    assert native_env["COLI_PREFIX_STORE"] == "0"
    assert "COLI_PREFIX_STORE_MB" not in native_env


def test_runtime_resolution_prefers_native(tmp_path: Path) -> None:
    native_c = tmp_path / "colibri" / "c"
    native_c.mkdir(parents=True)
    fb_dir = tmp_path / "fallback"
    fb_dir.mkdir(parents=True)

    native_launcher = native_c / "coli"
    native_engine = native_c / "qwen36"
    fb_launcher = fb_dir / "coli"
    fb_engine = fb_dir / "qwen36"
    for f in (native_launcher, fb_launcher, fb_engine):
        f.write_text("#!/bin/sh\n", encoding="utf-8")
        f.chmod(0o755)

    paths = EnginePaths(
        root=tmp_path,
        model_dir=tmp_path / "models" / "qwen36-35b-heretic",
        colibri_c_dir=native_c,
        native_launcher=native_launcher,
        native_engine=native_engine,
        fallback_launcher=fb_launcher,
        fallback_engine=fb_engine,
        patch_file=tmp_path / "native" / "baymax_qwen36.patch",
        state_dir=tmp_path / ".run",
        serve_log=tmp_path / ".run" / "serve.log",
        pid_file=tmp_path / ".run" / "gateway.pid",
        state_file=tmp_path / ".run" / "engine_state.json",
    )

    launcher, engine, is_custom = resolve_runtime(paths)
    assert is_custom is False and engine == fb_engine

    native_engine.write_text("#!/bin/sh\n", encoding="utf-8")
    native_engine.chmod(0o755)
    launcher2, engine2, is_custom2 = resolve_runtime(paths)
    assert is_custom2 is True and engine2 == native_engine and launcher2 == native_launcher


def test_build_native_reports_missing_dnf_cleanly(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "colibri" / "c").mkdir(parents=True)
    sysfs, proc, vk_hdr = _write_fake_hybrid_sysfs(tmp_path)
    monkeypatch.setattr("local_ai.hardware.shutil.which", lambda _cmd: None)
    topo = discover_topology(sysfs_root=sysfs, proc_root=proc, vulkan_header_path=vk_hdr)
    paths = EnginePaths.discover(root=tmp_path)

    res = apply_and_build_native(paths=paths, topology=topo)
    assert res["ok"] is False
    assert "sudo dnf install" in res["install_command"]
    assert "gcc" in res["missing"]


def test_cli_subcommand_parsing() -> None:
    parser = build_parser()
    a_start = parser.parse_args(["start", "--profile", "lean", "--port", "8100"])
    assert a_start.command == "start" and a_start.profile == "lean" and a_start.port == 8100
    a_default = parser.parse_args(["--thinking", "low", "--mode", "yolo"])
    assert a_default.command is None and a_default.thinking == "low" and a_default.mode == "yolo"
    a_chat = parser.parse_args(["chat", "--profile", "baymax"])
    assert a_chat.command == "chat" and a_chat.profile == "baymax"
    a_model = parser.parse_args(["model", "install", "--pack"])
    assert a_model.command == "model" and a_model.action == "install" and a_model.pack is True


def test_model_discovery_and_active_switch(tmp_path: Path) -> None:
    m1 = tmp_path / "models" / "alt-model"
    m2 = tmp_path / "models" / "qwen36-35b-heretic"
    m1.mkdir(parents=True)
    m2.mkdir(parents=True)
    (m1 / "gguf.json").write_text("{}", encoding="utf-8")
    (m2 / "gguf.json").write_text("{}", encoding="utf-8")

    paths = EnginePaths.discover(root=tmp_path)
    assert paths.model_dir == m2
    set_active_model("alt-model", paths)
    assert EnginePaths.discover(root=tmp_path).model_dir == m1
    snap = model_status_snapshot(EnginePaths.discover(root=tmp_path))
    assert snap["active_model_name"] == "alt-model"
    assert snap["download_total_bytes"] == BAYMAX_MODEL_BYTES
    assert snap["installed_models"] == ["alt-model", "qwen36-35b-heretic"]


def test_permission_modes_and_session_rules(tmp_path: Path) -> None:
    inside = tmp_path / "demo.txt"
    outside = tmp_path.parent / "secret.txt"

    policy = ToolAccessPolicy(cwd=tmp_path, mode=PermissionMode.AUTO_READ)
    assert policy.check("read_file", {"path": str(inside)}) == "allow"
    assert policy.check("read_file", {"path": str(outside)}) == "ask"
    assert policy.check("write_file", {"path": str(inside)}) == "ask"
    assert policy.check("run_command", {"command": "ls -la"}) == "ask"

    policy.mode = PermissionMode.AUTO_EDIT
    assert policy.check("write_file", {"path": str(inside)}) == "allow"
    assert policy.check("write_file", {"path": str(outside)}) == "ask"
    assert policy.check("run_command", {"command": "pytest"}) == "ask"

    policy.allow_always("run_command", {"command": "pytest -q"})
    assert policy.check("run_command", {"command": "pytest tests/"}) == "allow"
    assert policy.check("run_command", {"command": "pytest && rm -rf /"}) == "ask"

    policy.tools_enabled = False
    assert policy.check("read_file", {"path": str(inside)}) == "deny"


def test_tools_roundtrip_and_diff_preview(tmp_path: Path) -> None:
    res = asyncio.run(execute_tool("write_file", {"path": "a.py", "content": "x = 1\ny = 2\n"}, tmp_path))
    assert res.ok
    assert (tmp_path / "a.py").read_text() == "x = 1\ny = 2\n"

    head, diff = preview_tool_call(
        "edit_file",
        {"path": "a.py", "target": "y = 2", "replacement": "y = 42"},
        tmp_path,
    )
    assert "Edit file" in head
    assert "-y = 2" in diff and "+y = 42" in diff

    res_edit = asyncio.run(
        execute_tool("edit_file", {"path": "a.py", "target": "y = 2", "replacement": "y = 42"}, tmp_path)
    )
    assert res_edit.ok

    res_read = asyncio.run(execute_tool("read_file", {"path": "a.py", "start_line": 1, "end_line": 2}, tmp_path))
    assert res_read.ok and "2: y = 42" in res_read.output

    res_search = asyncio.run(execute_tool("search_files", {"pattern": "y = 42"}, tmp_path))
    assert res_search.ok and "a.py:2:" in res_search.output

    res_cmd = asyncio.run(execute_tool("run_command", {"command": "echo ok_bash"}, tmp_path))
    assert res_cmd.ok and "ok_bash" in res_cmd.output


def test_build_chat_payload_thinking_levels() -> None:
    for level in THINKING_LEVELS:
        payload = build_chat_payload(
            model="qwen4-35b-a3b",
            messages=[{"role": "user", "content": "hi"}],
            thinking_level=level,
            tools=TOOL_SCHEMAS,
        )
        assert payload["reasoning_effort"] == level
        assert payload["enable_thinking"] is (level != "off")
        assert payload["preserve_thinking"] is True
        assert payload["tool_choice"] == "auto"

    with pytest.raises(ValueError):
        build_chat_payload(
            model="qwen4-35b-a3b",
            messages=[{"role": "user", "content": "hi"}],
            thinking_level="invalid",
            tools=None,
        )


def test_static_system_prefix_across_directories(tmp_path: Path) -> None:
    d1 = tmp_path / "proj_a"
    d2 = tmp_path / "proj_b"
    m1 = build_request_messages(d1, [{"role": "user", "content": "hi"}], tools_enabled=True)
    m2 = build_request_messages(d2, [{"role": "user", "content": "hi"}], tools_enabled=True)
    assert m1[0]["content"] == m2[0]["content"]
    assert str(d1) in m1[1]["content"]
    assert str(d2) in m2[1]["content"]


def test_baymax_inline_app_brand_theme_and_commands(tmp_path: Path) -> None:
    assert BRAND_NAME == "Baymax ♥"
    assert ACCENT_HEX == "#FFC799"
    assert AgentTUI is BaymaxTerminalApp and DiviTerminalApp is BaymaxTerminalApp

    mem_store = BaymaxMemoryStore(state_root=tmp_path / ".baymax")

    async def run() -> None:
        buf = io.StringIO()
        console = Console(file=buf, force_terminal=False, width=100)
        app = BaymaxTerminalApp(
            cwd=tmp_path,
            thinking="high",
            mode=PermissionMode.AUTO_READ,
            profile="baymax",
            console=console,
            memory_store=mem_store,
        )
        assert app.cycle_thinking() == "xhigh"
        assert app.cycle_thinking() == "off"
        assert app.cycle_mode() == PermissionMode.AUTO_EDIT

        toolbar_text = "".join(txt for _, txt in app._bottom_toolbar_tokens())
        assert "Baymax ♥" in toolbar_text
        assert "baymax" in toolbar_text

        await app.handle_slash("/thinking low")
        assert app.thinking_level == "low"

        await app.handle_slash("/mode yolo")
        assert app.policy.mode == PermissionMode.YOLO

        await app.handle_slash("/profile lean")
        assert app.profile_name == "lean"

        await app.handle_slash("/hardware")
        await app.handle_slash("/tools off")
        assert app.policy.tools_enabled is False

        await app.handle_slash("/quit")
        assert app._should_exit is True

    asyncio.run(run())


def test_baymax_memory_web_parse_and_compaction(tmp_path: Path) -> None:
    store = BaymaxMemoryStore(state_root=tmp_path / ".baymax")
    res_rem = asyncio.run(
        execute_tool(
            "remember_fact",
            {"key": "ram_cap", "value": "12.5 GiB", "category": "engine"},
            tmp_path,
            memory=store,
        )
    )
    assert res_rem.ok and "ram_cap" in res_rem.output
    res_rec = asyncio.run(execute_tool("recall_memory", {"query": "12.5"}, tmp_path, memory=store))
    assert res_rec.ok and "12.5 GiB" in res_rec.output
    assert sanitize_search_query("  , who made linux?") == "who made linux?"
    parsed = parse_ddg_lite(
        '<a class="result-link" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.org%2Fdoc">Docs</a>'
        '<td class="result-snippet">Helpful snippet</td>'
    )
    assert len(parsed) == 1 and parsed[0]["url"] == "https://example.org/doc"
    compacted = compact_history([{"role": "user", "content": f"msg {i}"} for i in range(8)], keep_last=3)
    assert len(compacted) == 4 and "Compacted earlier context" in compacted[0]["content"]


def test_baymax_inline_tool_approval_and_execution_flow(tmp_path: Path) -> None:
    mem_store = BaymaxMemoryStore(state_root=tmp_path / ".baymax")

    async def run() -> None:
        buf = io.StringIO()
        console = Console(file=buf, force_terminal=False, width=100)
        approvals_seen: list[tuple[str, str]] = []

        async def fake_approve(name: str, args: dict[str, object], headline: str, body: str) -> tuple[str, str]:
            approvals_seen.append((name, headline))
            return "once", ""

        app = BaymaxTerminalApp(
            cwd=tmp_path,
            thinking="high",
            mode=PermissionMode.ASK,
            console=console,
            approval_handler=fake_approve,
            memory_store=mem_store,
        )
        calls_seen: list[list[dict[str, object]]] = []

        async def fake_stream_chat(*, model, messages, thinking_level, tools, temperature=None, max_tokens=None):
            calls_seen.append(list(messages))
            if len(calls_seen) == 1:
                yield StreamEvent(kind="reasoning", text="Need to run echo.")
                yield StreamEvent(
                    kind="tool_calls",
                    tool_calls=[
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "run_command", "arguments": '{"command": "echo hello_baymax"}'},
                        }
                    ],
                )
                yield StreamEvent(kind="done", finish_reason="tool_calls")
            else:
                yield StreamEvent(kind="content", text="Ran the command cleanly.")
                yield StreamEvent(kind="usage", usage={"prompt_tokens": 50, "completion_tokens": 12})
                yield StreamEvent(kind="done", finish_reason="stop")

        app.client.stream_chat = fake_stream_chat  # type: ignore[method-assign]

        await app.handle_user_input("run echo")

        assert len(calls_seen) == 2
        assert len(approvals_seen) == 1 and approvals_seen[0][0] == "run_command"
        assert any(m.get("role") == "tool" and "hello_baymax" in str(m.get("content")) for m in app.messages)
        assert app.last_answer == "Ran the command cleanly."
        assert app.last_decode_tok_s is not None
        assert "Baymax ♥" in buf.getvalue()

    asyncio.run(run())


def test_rich_download_progress_helper(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dst = tmp_path / "weights.gguf"
    dst.write_bytes(b"a" * 512)

    class _FakeProc:
        def __init__(self, cmd, **_kwargs) -> None:
            self.cmd = cmd
            self.polls = 0
            self.returncode = 0
            self.stderr = io.StringIO("")

        def poll(self):
            self.polls += 1
            if self.polls == 1:
                dst.write_bytes(b"a" * 2048)
                return None
            return 0

    monkeypatch.setattr("local_ai.engine.subprocess.Popen", _FakeProc)
    _download_with_rich_progress(
        url="https://example.invalid/weights.gguf",
        dst=dst,
        label="[1/1] weights.gguf",
        expected_size=2048,
    )
    assert dst.stat().st_size == 2048


def test_baymax_13gb_hard_cap_and_cgroup_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    from local_ai.engine import BAYMAX_HARD_RAM_CAP_GIB, _wrap_systemd_memory_guard, compute_safe_ram_budget

    # Never exceeds 13.0 GiB hard ceiling even if higher requested.
    gb, note = compute_safe_ram_budget(16.0, 14.8)
    assert gb == BAYMAX_HARD_RAM_CAP_GIB
    assert note is None

    # Stays fixed at 12.5 GiB whenever >= 13.3 GiB is available (no premature shrinking to 11.9 GiB).
    gb_fixed, note_fixed = compute_safe_ram_budget(12.5, 13.3)
    assert gb_fixed == 12.5 and note_fixed is None
    gb_idle, note_idle = compute_safe_ram_budget(12.5, 13.6)
    assert gb_idle == 12.5 and note_idle is None

    # Shrinks proportionally only when MemAvailable drops below 13.3 GiB (preserving 0.8 GiB OS headroom).
    gb_edge, note_edge = compute_safe_ram_budget(12.5, 13.2)
    assert gb_edge == 12.4 and note_edge is not None and "Clamped" in note_edge
    gb_tight, note_tight = compute_safe_ram_budget(12.5, 12.0)
    assert gb_tight == 11.2
    assert note_tight is not None and "Clamped" in note_tight

    monkeypatch.setattr("local_ai.engine.shutil.which", lambda name: "/usr/bin/systemd-run")
    monkeypatch.delenv("BAYMAX_NO_CGROUP", raising=False)
    guarded = _wrap_systemd_memory_guard(["python3", "coli", "serve"])
    assert guarded[0] == "/usr/bin/systemd-run"
    assert "MemoryMax=13312M" in guarded
    assert "MemorySwapMax=1024M" in guarded


def test_baymax_full_tui_black_sidebar_thoughts_selectors_and_permissions(tmp_path: Path) -> None:
    from textual.widgets import Button, Collapsible, ListView, Select, Static
    from local_ai.tui import BaymaxFullTUI, PERMISSION_BRIEFS

    mem_store = BaymaxMemoryStore(state_root=tmp_path / ".baymax")
    mem_store.log_message("user", "Inspect colibri cache")
    mem_store.log_message("assistant", "Cache has 97 slots per layer.")
    old_sid = mem_store.session_id
    mem_store.start_new_session()

    assert "background: #000000;" in BaymaxFullTUI.CSS
    assert "#FFC799" in BaymaxFullTUI.CSS

    async def run() -> None:
        tui = BaymaxFullTUI(cwd=tmp_path, memory_store=mem_store, thinking="low", mode=PermissionMode.AUTO_READ)
        async with tui.run_test() as pilot:
            await pilot.pause()

            # Sidebar lists the previous conversation and allows jumping back in.
            lv = tui.query_one("#conv-list", ListView)
            assert len(lv.children) == 1
            lv.index = 0
            lv.action_select_cursor()
            await pilot.pause()
            assert tui.memory.session_id == old_sid
            assert len(tui.messages) == 2

            # Thinking effort selection box works.
            sel = tui.query_one("#think-effort", Select)
            sel.value = "high"
            await pilot.pause()
            assert tui.thinking_level == "high"

            # Permissions selection box & brief strip cover every mode.
            brief_txt = str(tui.query_one("#perm-brief", Static).render())
            for mode in PermissionMode.cycle_order():
                assert PERMISSION_BRIEFS[mode] in brief_txt
            psel = tui.query_one("#perm-select", Select)
            psel.value = "yolo"
            await pilot.pause()
            assert tui.policy.mode == PermissionMode.YOLO

            # Thinking visibility button expands & collapses mounted thought boxes.
            col = Collapsible(Static("internal step"), title="Thought", collapsed=True, classes="thought-box")
            tui.query_one("#chat-scroll").mount(col)
            await pilot.pause()
            assert col.collapsed is True
            await pilot.click("#toggle-thoughts")
            await pilot.pause()
            assert tui.show_thinking is True
            assert col.collapsed is False
            await pilot.click("#toggle-thoughts")
            await pilot.pause()
            assert tui.show_thinking is False
            assert col.collapsed is True

    asyncio.run(run())


def test_cli_auto_stops_engine_on_exit_unless_keep_daemon(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from local_ai import cli

    calls: list[str] = []
    monkeypatch.setattr(cli, "probe_health", lambda *a, **kw: None)
    monkeypatch.setattr(cli, "start_engine", lambda **kw: (calls.append("start") or {"status": "started", "warnings": []}))
    monkeypatch.setattr(cli, "stop_engine", lambda **kw: (calls.append("stop") or {"offline": True}))

    class _DummyApp:
        def __init__(self, **_kw) -> None:
            pass

        async def run(self) -> None:
            calls.append("run")

    monkeypatch.setattr(cli, "BaymaxTerminalApp", _DummyApp)
    monkeypatch.setattr(cli.sys.stdin, "isatty", lambda: False)
    cli.main(["--inline", "--cwd", str(tmp_path)])
    assert calls == ["start", "run", "stop"]

    calls.clear()
    cli.main(["--inline", "--keep-daemon", "--cwd", str(tmp_path)])
    assert calls == ["start", "run"]

    # Even if a local engine was already running before `baymax`, exit stops it unless --keep-daemon.
    calls.clear()
    monkeypatch.setattr(cli, "probe_health", lambda *a, **kw: {"status": "ok"})
    cli.main(["--inline", "--cwd", str(tmp_path)])
    assert calls == ["run", "stop"]

    calls.clear()
    cli.main(["--inline", "--keep-daemon", "--cwd", str(tmp_path)])
    assert calls == ["run"]


def test_attached_mode_runs_in_konsole_without_systemd_or_setsid(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from local_ai import engine

    seen: dict[str, object] = {}
    (tmp_path / "models" / "qwen36-35b-heretic").mkdir(parents=True, exist_ok=True)
    cdir = tmp_path / "colibri" / "c"
    cdir.mkdir(parents=True, exist_ok=True)
    for fn in ("coli", "qwen36"):
        p = cdir / fn
        p.write_text("#!/bin/sh\n", encoding="utf-8")
        p.chmod(0o755)
    paths = engine.EnginePaths.discover(tmp_path)

    class _FakeProc:
        pid = 42424

        def poll(self):
            return None

    def _fake_popen(cmd, **kwargs):
        seen["cmd"] = cmd
        seen["start_new_session"] = kwargs.get("start_new_session")
        seen["env"] = kwargs.get("env")
        return _FakeProc()

    monkeypatch.setattr(engine, "probe_health", lambda *a, **kw: {"status": "ok"} if seen else None)
    monkeypatch.setattr(engine, "_stop_conflicting_kedo", lambda: [])
    monkeypatch.setattr(engine.subprocess, "Popen", _fake_popen)

    res = engine.start_engine(paths=paths, attached=True, parent_pid=9999)
    assert res["status"] == "started"
    assert seen["cmd"][0] != "/usr/bin/systemd-run"
    assert seen["start_new_session"] is False
    assert seen["env"]["Q36_PARENT_DEATH_SIG"] == "9999"


def test_baymax_default_cli_uses_terminal_ui_and_chat_resume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from local_ai import cli, tui

    picked: list[str] = []
    monkeypatch.setattr(cli, "probe_health", lambda *a, **kw: {"status": "ok"})
    monkeypatch.setattr(cli, "stop_engine", lambda **kw: {"offline": True})
    monkeypatch.setattr(cli.sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(cli.sys.stdout, "isatty", lambda: True)

    class _DummyInline:
        def __init__(self, **_kw) -> None:
            picked.append("inline")

        async def run(self) -> None:
            pass

    class _DummyFull:
        def __init__(self, **_kw) -> None:
            picked.append("full")

        def run(self) -> None:
            pass

    monkeypatch.setattr(cli, "BaymaxTerminalApp", _DummyInline)
    monkeypatch.setattr(tui, "BaymaxFullTUI", _DummyFull)

    cli.main(["--no-setup", "--cwd", str(tmp_path)])
    cli.main(["--no-setup", "--full-tui", "--cwd", str(tmp_path)])
    assert picked == ["inline", "full"]

    # Verify /chats, /resume, /new, /clear, /mode briefs, and timings speed reporting.
    mem = BaymaxMemoryStore(state_root=tmp_path / ".baymax")
    mem.log_message("user", "Optimize MTP draft vocab")
    mem.log_message("assistant", "Fix GGUF lm_head check in qwen36_mtp.h.")
    old_sid = mem.session_id
    mem.start_new_session()

    async def run_ui() -> None:
        buf = io.StringIO()
        con = Console(file=buf, force_terminal=False, width=100)
        app = BaymaxTerminalApp(cwd=tmp_path, console=con, memory_store=mem, thinking="low")

        await app.handle_slash("/chats")
        assert "Optimize MTP draft vocab" in buf.getvalue()

        await app.handle_slash("/resume 1")
        assert app.memory.session_id == old_sid
        assert len(app.messages) == 2

        await app.handle_slash("/mode")
        assert "auto-read" in buf.getvalue() and "yolo" in buf.getvalue()

        await app.handle_slash("/new")
        assert app.memory.session_id != old_sid and app.messages == []

        async def fake_stream(**_kw):
            yield StreamEvent(kind="content", text="Fast reply.")
            yield StreamEvent(
                kind="usage",
                usage={"prompt_tokens": 20, "completion_tokens": 4},
                timings={"predicted_per_second": 28.4},
            )
            yield StreamEvent(kind="done", finish_reason="stop")

        app.client.stream_chat = fake_stream  # type: ignore[method-assign]
        await app.handle_user_input("hi")
        assert app.last_decode_tok_s == 28.4
        assert "28.4 tok/s" in buf.getvalue()

    asyncio.run(run_ui())


def test_formatting_normalizer_and_streaming_markdown_renderer() -> None:
    from local_ai.formatting import TerminalMarkdownStream, normalize_markdown_reply

    raw = (
        "**Overview:**\n"
        "- Use `read_file` first.\n"
        "- See https://example.com/_test_path\n\n"
        "**1. Code Sample**\n"
        "```python\n"
        "def add(a, b):\n"
        "    return a + b\n"
    )
    norm = normalize_markdown_reply(raw)
    assert "## Overview" in norm
    assert "## 1. Code Sample" in norm
    assert "- Use `read_file` first." in norm
    assert norm.rstrip().endswith("```")

    tty_out: list[str] = []
    stream = TerminalMarkdownStream(tty_out.append, is_tty=True, width=80)
    for ch in ("**Plan:**\n", "- First item with `cmd` and **bold**\n```bash\necho hi\n```"):
        stream.feed(ch)
    stream.finish()
    rendered = "".join(tty_out)
    assert "Plan" in rendered and "**Plan:**" not in rendered
    assert "┌─" in rendered and "bash" in rendered and "└" in rendered
    assert "\033[" in rendered


def test_adaptive_thinking_gate_and_tool_recovery(tmp_path: Path) -> None:
    from local_ai.client import (
        APP_THINKING_MODES,
        classify_turn_thinking,
        recover_tool_calls_from_text,
        repair_tool_json_args,
        soft_think_budget_for,
    )

    assert "auto" in APP_THINKING_MODES
    assert classify_turn_thinking([{"role": "user", "content": "hey"}])[0] == "off"
    assert classify_turn_thinking([{"role": "user", "content": "Debug race condition and optimize throughput"}])[0] == "high"
    assert classify_turn_thinking(
        [
            {"role": "user", "content": "check test file"},
            {"role": "assistant", "content": None},
            {"role": "tool", "content": "1: print('ok')"},
        ],
        step=1,
    )[0] == "off"
    assert classify_turn_thinking(
        [
            {"role": "user", "content": "fix bug"},
            {"role": "tool", "content": "Traceback: exit_code: 1"},
        ],
        step=1,
    )[0] == "medium"
    assert soft_think_budget_for("high") == ("high", None)

    repaired, err = repair_tool_json_args('{"path": "foo.py",}')
    assert err is None and repaired == {"path": "foo.py"}
    bad_args, bad_err = repair_tool_json_args('{"broken": ')
    assert bad_args is None and bad_err and "Invalid JSON" in bad_err

    cleaned, calls = recover_tool_calls_from_text(
        'Checking file\n<tool_call>read_file<arg_key>path</arg_key><arg_value>src/a.py</arg_value></tool_call>'
    )
    assert cleaned == "Checking file"
    assert len(calls) == 1 and calls[0]["function"]["name"] == "read_file"
    assert '"src/a.py"' in calls[0]["function"]["arguments"]


def test_parallel_tools_multi_edit_undo_search_and_auto_think_break(tmp_path: Path) -> None:
    from local_ai.tools import FileUndoStack

    (tmp_path / "src").mkdir()
    target_f = tmp_path / "src" / "demo.py"
    target_f.write_text("alpha = 1\nbeta = 2\n", encoding="utf-8")
    (tmp_path / "src" / "blob.png").write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00binary")

    stack = FileUndoStack()
    res_search = asyncio.run(execute_tool("search_files", {"pattern": "alpha|PNG", "glob": "*.py"}, tmp_path))
    assert res_search.ok and "demo.py:1:" in res_search.output and "blob.png" not in res_search.output

    head, diff = preview_tool_call(
        "multi_edit",
        {
            "path": "src/demo.py",
            "edits": [
                {"target": "alpha = 1", "replacement": "alpha = 10"},
                {"target": "beta = 2", "replacement": "beta = 20"},
            ],
        },
        tmp_path,
    )
    assert "Multi-edit" in head and "+alpha = 10" in diff and "+beta = 20" in diff

    res_me = asyncio.run(
        execute_tool(
            "multi_edit",
            {
                "path": "src/demo.py",
                "edits": [
                    {"target": "alpha = 1", "replacement": "alpha = 10"},
                    {"target": "beta = 2", "replacement": "beta = 20"},
                ],
            },
            tmp_path,
            undo_stack=stack,
        )
    )
    assert res_me.ok and "alpha = 10\nbeta = 20\n" == target_f.read_text()

    # Run BaymaxTerminalApp with invalid JSON + parallel read_file + auto-think overflow + /undo.
    mem = BaymaxMemoryStore(state_root=tmp_path / ".baymax")

    async def run() -> None:
        buf = io.StringIO()
        con = Console(file=buf, force_terminal=False, width=100)
        app = BaymaxTerminalApp(base_url="http://127.0.0.1:19999", cwd=tmp_path, thinking="auto", mode=PermissionMode.AUTO_EDIT, console=con, memory_store=mem)
        app.undo_stack = stack

        efforts_seen: list[str] = []

        async def fake_stream(*, model, messages, thinking_level, tools, temperature=None, max_tokens=None):
            efforts_seen.append(thinking_level)
            if len(efforts_seen) == 1:
                # Simulate runaway reasoning in auto mode triggering soft cutoff + retry with off.
                yield StreamEvent(kind="reasoning", text="x" * 6000)
                yield StreamEvent(kind="done", finish_reason="stop")
            elif len(efforts_seen) == 2:
                yield StreamEvent(
                    kind="tool_calls",
                    tool_calls=[
                        {"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "src/demo.py"}'}},
                        {"id": "c2", "type": "function", "function": {"name": "list_dir", "arguments": '{"path": "src"}'}},
                        {"id": "c3", "type": "function", "function": {"name": "read_file", "arguments": '{"bad_json'}},
                    ],
                )
                yield StreamEvent(kind="done", finish_reason="tool_calls")
            else:
                yield StreamEvent(kind="content", text="**Summary:**\nAll checks done.")
                yield StreamEvent(kind="usage", usage={"prompt_tokens": 200, "completion_tokens": 8})
                yield StreamEvent(kind="done", finish_reason="stop")

        app.client.stream_chat = fake_stream  # type: ignore[method-assign]
        await app.handle_user_input("Fix and check src/demo.py carefully")

        assert efforts_seen == ["medium", "off", "off"]
        assert "running 2 read-only tools in parallel" in buf.getvalue()
        assert any(m.get("role") == "tool" and "Invalid JSON tool arguments" in str(m.get("content")) for m in app.messages)
        assert app.last_answer == "**Summary:**\nAll checks done."
        toolbar_txt = "".join(t for _, t in app._bottom_toolbar_tokens())
        assert "ctx:" in toolbar_txt and "undo:1" in toolbar_txt

        await app.handle_slash("/undo")
        assert target_f.read_text() == "alpha = 1\nbeta = 2\n"

    asyncio.run(run())


def test_phase_b_structured_html_and_web_research(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import json
    from local_ai import internet

    sample_html = (
        "<html><head><title>Fast AVX-VNNI Docs</title><script>bad()</script></head>"
        "<body><nav><a href='/nav'>Nav Link</a></nav>"
        "<main><h1>Vector Kernels</h1><h2>Q6_K_R16</h2>"
        "<p>Runs interleaved 16-row SIMD kernels.</p>"
        "<pre><code>gq_r16_rows(t, y, S, W, a, I);</code></pre>"
        "<a href='/details'>Full Spec</a>"
        "</main><footer>Copyright footer noise</footer></body></html>"
    )
    page = internet.extract_structured_page(sample_html, base_url="https://docs.example.org/avx")
    assert page["title"] == "Fast AVX-VNNI Docs"
    assert page["headings"] == [{"level": 1, "text": "Vector Kernels"}, {"level": 2, "text": "Q6_K_R16"}]
    assert page["code_blocks"] == ["gq_r16_rows(t, y, S, W, a, I);"]
    assert "Nav Link" not in page["main_text"] and "footer noise" not in page["main_text"]
    assert page["out_links"] == [{"text": "Full Spec", "url": "https://docs.example.org/details"}]

    async def fake_web_search(q, *, max_results=6, category="auto", domains=None):
        return [
            {"rank": 1, "source": "web", "domain": "one.example", "title": "One", "url": "https://one.example/a", "snippet": "A"},
            {"rank": 2, "source": "web", "domain": "one.example", "title": "One B", "url": "https://one.example/b", "snippet": "B"},
            {"rank": 3, "source": "github", "domain": "two.example", "title": "Two", "url": "https://two.example/c", "snippet": "C"},
        ][:max_results]

    async def fake_fetch_url(url, *, max_chars=4000):
        return {
            "url": url,
            "domain": internet._domain_of(url),
            "status_code": 200,
            "content_type": "text/html",
            "title": f"Page {url}",
            "headings": [{"level": 1, "text": "Intro"}],
            "code_blocks": [],
            "out_links": [],
            "content": f"Content from {url}",
            "truncated": False,
        }

    monkeypatch.setattr(internet, "web_search", fake_web_search)
    monkeypatch.setattr(internet, "fetch_url", fake_fetch_url)

    res = asyncio.run(execute_tool("web_research", {"query": "avx vnni q6k", "max_sources": 2}, tmp_path))
    assert res.ok
    parsed = json.loads(res.output)
    assert parsed["succeeded"] == 2
    # Must prioritize domain diversity (one.example + two.example instead of 2x one.example).
    assert [s["domain"] for s in parsed["sources"]] == ["one.example", "two.example"]


def test_current_date_injection_and_fresh_model_search_routing(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from local_ai import internet
    from local_ai.client import classify_turn_thinking
    from local_ai.memory import current_datetime_context

    monkeypatch.setenv("BAYMAX_CURRENT_DATE", "2026-12-15 (Tue)")
    assert current_datetime_context() == "2026-12-15 (Tue)"
    msgs = build_request_messages(tmp_path, [{"role": "user", "content": "latest qwen models?"}], tools_enabled=True)
    assert "[today: 2026-12-15 (Tue)]" in msgs[1]["content"] or "today: 2026-12-15 (Tue)" in msgs[1]["content"]
    # Static prefix must remain invariant across dates so KV cache stays intact.
    monkeypatch.setenv("BAYMAX_CURRENT_DATE", "2026-12-16 (Wed)")
    msgs2 = build_request_messages(tmp_path, [{"role": "user", "content": "latest qwen models?"}], tools_enabled=True)
    assert msgs[0]["content"] == msgs2[0]["content"]

    # Ensure casual prefix + real question ("hey , tell me what are the models ?") is not forced to off.
    assert classify_turn_thinking([{"role": "user", "content": "hey , tell me what are the latest qwen models ?"}])[0] != "off"
    assert classify_turn_thinking([{"role": "user", "content": "hey!"}])[0] == "off"

    # Intent routing and recency scoring prioritize HuggingFace/News over undated Wikipedia.
    assert internet._resolve_category("latest qwen models", "auto") == "models"
    assert internet._resolve_category("python asyncio timeout error", "auto") == "code"
    assert internet._resolve_category("latest tech news today", "auto") == "news"

    hf_score = internet._score_hit(
        {"source": "huggingface", "title": "Qwen/Qwen4-35B-A3B", "url": "https://huggingface.co/Qwen/Qwen4-35B-A3B", "snippet": "Dec release", "published_at": "2026-12-08"},
        ["qwen", "models"],
        (),
        category="models",
        want_fresh=True,
    )
    wiki_score = internet._score_hit(
        {"source": "wikipedia", "title": "Qwen", "url": "https://en.wikipedia.org/wiki/Qwen", "snippet": "Older article", "published_at": ""},
        ["qwen", "models"],
        (),
        category="models",
        want_fresh=True,
    )
    assert hf_score > wiki_score

    # Verify Bing redirect unwrapping & RFC date normalization.
    unwrapped = internet._unwrap_bing_news_url("https://www.bing.com/news/apiclick.aspx?url=https%3a%2f%2fventurebeat.com%2fqwen4")
    assert unwrapped == "https://venturebeat.com/qwen4"
    assert internet._parse_iso_date("Fri, 04 Dec 2026 11:44:00 GMT") == "2026-12-04"


def test_autonomous_web_decision_query_crafting_and_no_slash_web(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import json

    from local_ai import internet
    from local_ai.app import SLASH_COMMANDS
    from local_ai.client import StreamEvent, classify_turn_thinking, is_stale_cutoff_reply, soft_think_budget_for
    from local_ai.engine import BAYMAX_MODEL_DISPLAY
    from local_ai.memory import BAYMAX_SYSTEM_PROMPT, BaymaxMemoryStore
    from local_ai.tools import _compact_json

    assert "/web" not in SLASH_COMMANDS
    assert "Autonomous internet decision" in BAYMAX_SYSTEM_PROMPT
    assert "NEVER copy the user's raw sentence" in BAYMAX_SYSTEM_PROMPT
    assert internet._core_query_terms("what are the latest qwen models ?") == ["qwen"]
    assert internet._title_dedup_key("Alibaba latest Qwen 4 model - Tom's Hardware") == internet._title_dedup_key(
        "Alibaba latest Qwen 4 model"
    )
    assert classify_turn_thinking([{"role": "user", "content": "[cwd: /tmp | today: 2026-12-15 (Tue)]\nhi"}]) == ("off", None)
    assert classify_turn_thinking([{"role": "user", "content": "[today: 2026-12-15]\nwhy is mtp slow?"}]) == ("low", 2400)
    assert soft_think_budget_for("medium") == ("medium", None)
    assert is_stale_cutoff_reply("what are the latest qwen models?", "As of my knowledge cutoff, I don't have real-time updates.")

    huge = {"today": "2026-12-15", "sources": [{"url": "https://huggingface.co/Qwen/Qwen4", "excerpt": "X" * 8000}]}
    trimmed = _compact_json(huge, limit=900)
    assert len(trimmed) <= 900
    assert json.loads(trimmed)["today"] == "2026-12-15"

    seen_queries: list[str] = []

    async def fake_web_research(query: str, *, max_sources: int = 2, category: str = "auto", domains=None):
        seen_queries.append(query)
        return {
            "today": "2026-12-15",
            "query": query,
            "category": category,
            "fetched": 1,
            "succeeded": 1,
            "failed": 0,
            "sources": [
                {
                    "source": "huggingface",
                    "domain": "huggingface.co",
                    "published_at": "2026-12-08",
                    "url": "https://huggingface.co/Qwen/Qwen4-35B-A3B",
                    "title": "Qwen/Qwen4-35B-A3B",
                    "headings": [],
                    "excerpt": "Released Dec 8, 2026 on HuggingFace.",
                }
            ],
        }

    monkeypatch.setattr("local_ai.tools.web_research", fake_web_research)

    async def run_autonomous() -> None:
        buf = io.StringIO()
        app = BaymaxTerminalApp(
            base_url="http://127.0.0.1:19999",
            cwd=tmp_path,
            console=Console(file=buf, force_terminal=False, width=100),
            memory_store=BaymaxMemoryStore(tmp_path / ".baymax"),
        )
        app.status.online = True
        app.status.model_id = BAYMAX_MODEL_DISPLAY

        turn_steps = 0

        async def fake_stream_chat(*, model, messages, thinking_level, tools, temperature=None, max_tokens=None):
            nonlocal turn_steps
            turn_steps += 1
            if turn_steps == 1:
                # Model understands natural user prompt and formulates its own distilled search query.
                yield StreamEvent(
                    kind="tool_calls",
                    tool_calls=[
                        {
                            "id": "call_auto_web_1",
                            "type": "function",
                            "function": {
                                "name": "web_research",
                                "arguments": json.dumps({"query": "Qwen4 35B A3B HuggingFace", "category": "models"}),
                            },
                        }
                    ],
                )
            else:
                assert any(m.get("role") == "tool" and "Qwen4-35B-A3B" in str(m.get("content")) for m in messages)
                yield StreamEvent(kind="content", text="## Latest Qwen Models\n- **Qwen4-35B-A3B** (Dec 8, 2026)")
                yield StreamEvent(kind="usage", usage={"prompt_tokens": 120, "completion_tokens": 18})

        async def fake_poll():
            app.status.online = True
            return app.status

        app.client.stream_chat = fake_stream_chat  # type: ignore[method-assign]
        app.client.fetch_status = fake_poll  # type: ignore[method-assign]

        await app.handle_user_input("hey , tell me what are the latest qwen models and their release date ?")
        rendered = buf.getvalue()
        assert seen_queries == ["Qwen4 35B A3B HuggingFace"]
        assert "Latest Qwen Models" in rendered
        assert "Qwen4-35B-A3B" in rendered
        assert app.last_answer.startswith("## Latest Qwen Models")
        assert [m["role"] for m in app.messages] == ["user", "assistant", "tool", "assistant"]

    asyncio.run(run_autonomous())


def test_option_b_conformal_head_and_plan_then_fast_exec(tmp_path: Path) -> None:
    from local_ai.baymax_head import BMHD_MAGIC, GateSample, fit_conformal_heads, write_bmhd
    from local_ai.client import PLAN_MODES, StreamEvent, resolve_gate_thinking, should_draft_plan
    from local_ai.engine import BAYMAX_MODEL_DISPLAY
    from local_ai.memory import BaymaxMemoryStore

    assert PLAN_MODES == ("auto", "on", "off")

    # Fit toy BMHD binary on separable 8-d synthetic hidden states and verify layout.
    samples = []
    for i in range(12):
        lbl = "chat_direct" if i < 4 else ("web_live" if i < 8 else "plan_workflow")
        plan_lbl = "draft_plan" if lbl == "plan_workflow" else "direct"
        vec = [0.0] * 8
        vec[0 if lbl == "chat_direct" else (1 if lbl == "web_live" else 2)] = 3.0
        vec[3 + (i % 3)] = 0.2
        samples.append(GateSample(prompt=f"p{i}", hidden=vec, labels={"route_lane": lbl, "needs_plan": plan_lbl}))

    heads, metrics = fit_conformal_heads(
        samples,
        {"route_lane": ("chat_direct", "web_live", "plan_workflow"), "needs_plan": ("direct", "draft_plan")},
        n_folds=3,
        alpha=0.12,
    )
    assert metrics["route_lane"]["oof_acc"] >= 0.9
    bin_path = tmp_path / "baymax_gate.bin"
    write_bmhd(bin_path, heads, hidden_dim=8)
    raw = bin_path.read_bytes()
    assert raw[:4] == BMHD_MAGIC and bin_path.stat().st_size > 100

    gate_plan = {
        "head_loaded": True,
        "head_ms": 0.021,
        "answers": {
            "route_lane": {"choice": "plan_workflow", "confidence": 0.94, "abstain": False, "route": "auto"},
            "needs_plan": {"choice": "draft_plan", "confidence": 0.91, "abstain": False, "route": "auto"},
            "think_effort": {"choice": "medium", "confidence": 0.88, "abstain": False, "route": "auto"},
        },
    }
    assert should_draft_plan("auto", [{"role": "user", "content": "audit app.py and fix tests"}], gate_plan) is True
    assert resolve_gate_thinking("auto", [{"role": "user", "content": "hi"}], step=0, gate=gate_plan, plan_active=True) == ("off", None, "plan-exec->off")
    assert resolve_gate_thinking(
        "auto",
        [{"role": "user", "content": "audit"}, {"role": "tool", "content": "Traceback: exit_code: 1"}],
        step=1,
        gate=gate_plan,
        plan_active=True,
    ) == ("medium", 4200, "plan-recover->medium")

    (tmp_path / "note.txt").write_text("baymax=ok\n", encoding="utf-8")

    async def run_plan_flow() -> None:
        buf = io.StringIO()
        app = BaymaxTerminalApp(
            base_url="http://127.0.0.1:19999",
            cwd=tmp_path,
            console=Console(file=buf, force_terminal=False, width=100),
            memory_store=BaymaxMemoryStore(tmp_path / ".baymax"),
        )
        app.status.online = True
        app.status.model_id = BAYMAX_MODEL_DISPLAY

        calls: list[tuple[str, int | None]] = []

        async def fake_gate(msgs, *, model=None, tools=None, dump_hidden=False, cache_slot=0):
            return gate_plan

        async def fake_stream(*, model, messages, thinking_level, tools, temperature=None, max_tokens=None):
            calls.append((thinking_level, max_tokens))
            if max_tokens == 140:
                yield StreamEvent(kind="content", text="1. Read `note.txt`\n2. Report value cleanly")
                return
            if len(calls) == 2:
                yield StreamEvent(
                    kind="tool_calls",
                    tool_calls=[
                        {"id": "p1", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "note.txt"}'}},
                    ],
                )
            else:
                yield StreamEvent(kind="content", text="## Done\n`note.txt` contains `baymax=ok`.")
                yield StreamEvent(kind="usage", usage={"prompt_tokens": 90, "completion_tokens": 12})

        async def fake_poll():
            app.status.online = True
            return app.status

        async def fake_poll():
            app.status.online = True
            return app.status

        app.client.fetch_status = fake_poll  # type: ignore[method-assign]
        app.client.eval_baymax_gate = fake_gate  # type: ignore[method-assign]
        app.client.stream_chat = fake_stream  # type: ignore[method-assign]
        app.client.fetch_status = fake_poll  # type: ignore[method-assign]

        await app.handle_slash("/plan")
        assert "plan mode: auto" in buf.getvalue()
        await app.handle_user_input("inspect note.txt and summarize cleanly")
        rendered = buf.getvalue()
        assert "Workflow Draft" in rendered
        assert "gate (0.021 ms)" in rendered
        # Both the draft step and post-plan execution steps ran with thinking=off for max speed.
        assert calls == [("off", 140), ("off", None), ("off", None)]
        assert "baymax=ok" in app.last_answer

    asyncio.run(run_plan_flow())


def test_confidence_function_catches_stale_qwen35_and_verifies_live(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import json

    from local_ai.client import StreamEvent, assess_turn_confidence
    from local_ai.engine import BAYMAX_MODEL_DISPLAY
    from local_ai.memory import BaymaxMemoryStore

    gate_web = {
        "head_loaded": True,
        "head_ms": 0.029,
        "answers": {
            "route_lane": {"choice": "web_live", "confidence": 0.89, "abstain": False, "route": "auto"},
            "web_cat": {"choice": "models", "confidence": 0.91, "abstain": False, "route": "auto"},
            "think_effort": {"choice": "low", "confidence": 0.85, "abstain": False, "route": "auto"},
            "needs_plan": {"choice": "direct", "confidence": 0.92, "abstain": False, "route": "auto"},
        },
    }
    direct_bad = assess_turn_confidence(
        "what are the latest qwen models ?",
        "The latest Qwen models are Qwen 3.5.",
        gate=gate_web,
        tool_outputs=[],
        web_used=0,
    )
    assert direct_bad.action == "force_web_verify" and direct_bad.score < 0.65 and direct_bad.suggested_category == "models"

    async def fake_web_research(query: str, *, max_sources: int = 2, category: str = "auto", domains=None):
        return {
            "today": "2026-12-15",
            "query": query,
            "category": category,
            "fetched": 2,
            "succeeded": 2,
            "failed": 0,
            "sources": [
                {
                    "source": "huggingface",
                    "domain": "huggingface.co",
                    "published_at": "2026-12-08",
                    "url": "https://huggingface.co/Qwen/Qwen4-35B-A3B",
                    "title": "Qwen/Qwen4-35B-A3B",
                    "headings": [],
                    "excerpt": "Released Dec 8, 2026.",
                },
                {
                    "source": "github",
                    "domain": "github.com",
                    "published_at": "2026-12-08",
                    "url": "https://github.com/QwenLM/Qwen4",
                    "title": "QwenLM/Qwen4",
                    "headings": [],
                    "excerpt": "Official Qwen4 repository.",
                },
            ],
        }

    monkeypatch.setattr("local_ai.tools.web_research", fake_web_research)

    async def run_conf() -> None:
        buf = io.StringIO()
        app = BaymaxTerminalApp(
            base_url="http://127.0.0.1:19999",
            cwd=tmp_path,
            console=Console(file=buf, force_terminal=False, width=100),
            memory_store=BaymaxMemoryStore(tmp_path / ".baymax"),
        )
        app.status.online = True
        app.status.model_id = BAYMAX_MODEL_DISPLAY

        step = 0

        async def fake_gate(msgs, *, model=None, tools=None, dump_hidden=False, cache_slot=0):
            return gate_web

        async def fake_stream(*, model, messages, thinking_level, tools, temperature=None, max_tokens=None):
            nonlocal step
            step += 1
            if step == 1:
                # Model initially forgets tools and claims stale Qwen 3.5!
                yield StreamEvent(kind="content", text="The latest Qwen models are Qwen 3.5.")
            elif step == 2:
                yield StreamEvent(
                    kind="tool_calls",
                    tool_calls=[
                        {
                            "id": "cw1",
                            "type": "function",
                            "function": {
                                "name": "web_research",
                                "arguments": json.dumps({"query": "Qwen4 35B A3B HuggingFace", "category": "models"}),
                            },
                        }
                    ],
                )
            else:
                yield StreamEvent(kind="content", text="## Latest Qwen Models\n- **Qwen4-35B-A3B** (Dec 8, 2026)")
                yield StreamEvent(kind="usage", usage={"prompt_tokens": 110, "completion_tokens": 18})

        async def fake_poll():
            app.status.online = True
            return app.status

        async def fake_poll():
            app.status.online = True
            return app.status

        app.client.fetch_status = fake_poll  # type: ignore[method-assign]
        app.client.eval_baymax_gate = fake_gate  # type: ignore[method-assign]
        app.client.stream_chat = fake_stream  # type: ignore[method-assign]
        app.client.fetch_status = fake_poll  # type: ignore[method-assign]

        await app.handle_user_input("what are the latest qwen models ?")
        rendered = buf.getvalue()
        # Stale hallucinated claim is caught BEFORE printing to terminal or saving to history.
        assert "Qwen 3.5" not in rendered
        assert "verifying via web_research (models)" in rendered
        assert "Qwen4-35B-A3B" in app.last_answer
        assert "conf 98%" in rendered

    asyncio.run(run_conf())


def test_hf_popularity_ranking_and_98pct_confidence_web_loop(monkeypatch, tmp_path: Path) -> None:
    import json
    from rich.console import Console
    from local_ai import internet
    from local_ai.client import StreamEvent, assess_turn_confidence
    from local_ai.engine import BAYMAX_MODEL_DISPLAY
    from local_ai.memory import BaymaxMemoryStore

    # 1. Popularity-weighted HF scoring beats 80-download repo metadata edits even with same-month lastModified.
    flagship = internet._score_hit(
        {
            "source": "huggingface",
            "title": "google/gemma-4-31B-it",
            "url": "https://huggingface.co/google/gemma-4-31B-it",
            "snippet": "[2026-03-11] image-text-to-text | downloads=5,130,229 likes=4491",
            "published_at": "2026-03-11",
            "downloads": 5_130_229,
        },
        ["gemma", "3", "4", "google"],
        (),
        category="models",
        want_fresh=True,
    )
    stale_card_edit = internet._score_hit(
        {
            "source": "huggingface",
            "title": "google/datagemma-rig-27b-it",
            "url": "https://huggingface.co/google/datagemma-rig-27b-it",
            "snippet": "[2026-12-11] text-generation | downloads=80 likes=118 | tags=[gemma2]",
            "published_at": "2026-12-11",
            "downloads": 80,
        },
        ["gemma", "3", "4", "google"],
        (),
        category="models",
        want_fresh=True,
    )
    assert flagship > stale_card_edit + 2.0

    # 2. Multi-version HF search splits "Gemma 3 4 ..." cleanly into official author=google & version slices.
    seen_params: list[dict[str, str]] = []

    class FakeResp:
        status_code = 200

        def __init__(self, payload: list[dict[str, Any]]) -> None:
            self._payload = payload

        def json(self) -> list[dict[str, Any]]:
            return self._payload

    class FakeClient:
        async def get(self, url: str, params: dict[str, str] | None = None):
            p = dict(params or {})
            seen_params.append(p)
            if p.get("author") == "google" and p.get("sort") == "downloads" and p.get("search") == "gemma":
                return FakeResp([{"id": "google/gemma-4-31B-it", "downloads": 5130229, "likes": 4491, "lastModified": "2026-03-11"}])
            if p.get("author") == "google" and p.get("search") == "gemma-3":
                return FakeResp([{"id": "google/gemma-3-27b-it", "downloads": 2100000, "likes": 3000, "lastModified": "2025-03-12"}])
            return FakeResp([])

    hf_hits = asyncio.run(
        internet._search_huggingface(FakeClient(), "Gemma 3 4 Google DeepMind release specifications", 5)  # type: ignore[arg-type]
    )
    hf_ids = {h["title"] for h in hf_hits}
    assert "google/gemma-4-31B-it" in hf_ids
    assert "google/gemma-3-27b-it" in hf_ids
    assert any(p.get("author") == "google" and p.get("sort") == "downloads" and p.get("search") == "gemma" for p in seen_params)
    assert any(p.get("author") == "google" and p.get("search") == "gemma-3" for p in seen_params)

    # 3. Confidence stays <98% on snippet-only web_search, removes the 2-call limit, and blocks duplicate queries.
    snippet_only = assess_turn_confidence(
        "what are the latest gemma models?",
        "Gemma 4 31B and 12B were released.",
        tool_outputs=[
            (
                "web_search",
                True,
                json.dumps({"results": [{"url": "https://huggingface.co/google/gemma-4-31B-it", "domain": "huggingface.co"}]}),
            )
        ],
        web_used=1,
    )
    assert snippet_only.action == "deepen_evidence" and snippet_only.score < 0.98

    async def fake_web_search(query: str, *, max_results: int = 5, category: str = "auto", domains=None):
        return {
            "today": "2026-12-15",
            "query": query,
            "category": category,
            "results": [
                {"source": "huggingface", "domain": "huggingface.co", "title": "google/gemma-4-31B-it", "url": "https://huggingface.co/google/gemma-4-31B-it"},
                {"source": "news", "domain": "ai.google.dev", "title": "Gemma 4 Lineup", "url": "https://ai.google.dev/gemma/docs"},
            ],
        }

    async def fake_fetch_url(url: str, *, max_chars: int = 8000):
        return {
            "url": url,
            "status_code": 200,
            "domain": "huggingface.co",
            "title": "google/gemma-4-31B-it",
            "content": "Gemma 4 includes 31B, 26B-A4B, 12B, E4B, E2B alongside Gemma 3.",
        }

    monkeypatch.setattr("local_ai.tools.web_search_structured", fake_web_search)
    monkeypatch.setattr("local_ai.tools.fetch_url", fake_fetch_url)

    async def run_multi_web() -> None:
        buf = io.StringIO()
        app = BaymaxTerminalApp(
            base_url="http://127.0.0.1:19999",
            cwd=tmp_path,
            console=Console(file=buf, force_terminal=False, width=100),
            memory_store=BaymaxMemoryStore(tmp_path / ".baymax"),
        )
        app.status.online = True
        app.status.model_id = BAYMAX_MODEL_DISPLAY

        step = 0

        async def fake_gate(msgs, *, model=None, tools=None, dump_hidden=False, cache_slot=0):
            return {"head_loaded": False}

        async def fake_stream(*, model, messages, thinking_level, tools, temperature=None, max_tokens=None):
            nonlocal step
            step += 1
            if step == 1:
                yield StreamEvent(
                    kind="tool_calls",
                    tool_calls=[
                        {"id": "ws1", "type": "function", "function": {"name": "web_search", "arguments": json.dumps({"query": "gemma models google", "category": "models"})}},
                    ],
                )
            elif step == 2:
                # Try answering with snippets only -> held off-screen & nudged because <98%!
                yield StreamEvent(kind="content", text="Gemma 4 31B is latest.")
            elif step == 3:
                # Perform 2nd search + 3rd call (fetch_url, exceeding old 2-call limit!) + duplicate search (deduped).
                yield StreamEvent(
                    kind="tool_calls",
                    tool_calls=[
                        {"id": "ws2", "type": "function", "function": {"name": "web_search", "arguments": json.dumps({"query": "gemma 4 benchmarks", "category": "models"})}},
                        {"id": "ws_dup", "type": "function", "function": {"name": "web_search", "arguments": json.dumps({"query": "gemma models google", "category": "models"})}},
                        {"id": "fu1", "type": "function", "function": {"name": "fetch_url", "arguments": json.dumps({"url": "https://huggingface.co/google/gemma-4-31B-it"})}},
                    ],
                )
            else:
                yield StreamEvent(kind="content", text="## Latest Gemma Models\n- Gemma 4 (`31B`, `26B-A4B`, `12B`, `E4B`, `E2B`)\n- Gemma 3")

        async def fake_poll():
            app.status.online = True
            return app.status

        app.client.fetch_status = fake_poll  # type: ignore[method-assign]
        app.client.eval_baymax_gate = fake_gate  # type: ignore[method-assign]
        app.client.stream_chat = fake_stream  # type: ignore[method-assign]

        await app.handle_user_input("what are the latest gemma models?")
        rendered = buf.getvalue()
        assert "Duplicate web lookup skipped" in "\n".join(str(m.get("content") or "") for m in app.messages)
        assert "conf 98%" in rendered
        assert "26B-A4B" in app.last_answer
        assert "gathering deeper web evidence toward 98%" in rendered

    asyncio.run(run_multi_web())


def test_adversarial_duplicate_loop_and_dangling_tool_call_recovery(monkeypatch, tmp_path: Path) -> None:
    import json
    from rich.console import Console
    from local_ai.client import StreamEvent, assess_turn_confidence, recover_tool_calls_from_text
    from local_ai.engine import BAYMAX_MODEL_DISPLAY
    from local_ai.memory import BaymaxMemoryStore

    # 1. Dangling unclosed `<tool_call>` tail must never leak into user-visible text.
    cleaned, calls = recover_tool_calls_from_text("Feasibility breakdown\n\n<tool_call>")
    assert cleaned == "Feasibility breakdown" and calls == []
    cleaned2, calls2 = recover_tool_calls_from_text("<tool_call>")
    assert cleaned2 == "" and calls2 == []

    # 2. Honest convergence when sparse searches (0 results) + realistic engineering answer run.
    sparse_ok = assess_turn_confidence(
        "what are the best 500M small llms as a master attacker apt?",
        (
            "## Reality Check: 500M Parameter APT Feasibility\n"
            "- No 500M model can autonomously watch an entire OS and invent zero-day exploits.\n"
            "- Closest open small models include Llama 3.2 1B and Cisco Antares for triage.\n"
            "- Use deterministic filters feeding a 1B-3B fine-tuned specialist instead."
        ),
        tool_outputs=[
            ("web_search", True, json.dumps({"today": "2026-12-15", "count": 0, "results": []})),
            (
                "web_search",
                True,
                json.dumps(
                    {
                        "today": "2026-12-15",
                        "count": 2,
                        "results": [
                            {"source": "news", "title": "Cisco Antares small language models", "url": "https://siliconangle.com/antares", "snippet": "Small models for vulnerability triage"},
                            {"source": "huggingface", "title": "meta-llama/Llama-3.2-1B-Instruct", "url": "https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct", "snippet": "1B LLM"},
                        ],
                    }
                ),
            ),
        ],
        web_used=2,
    )
    assert sparse_ok.action == "accept" and sparse_ok.score >= 0.98

    # 3. Greedy loop breaker: duplicate tool batch + dangling `<tool_call>` stops tool use cleanly (`tools=None`).
    async def fake_web_search(query: str, *, max_results: int = 5, category: str = "auto", domains=None):
        return {
            "today": "2026-12-15",
            "query": query,
            "category": category,
            "results": [
                {"source": "news", "domain": "siliconangle.com", "title": "Cisco Antares", "url": "https://siliconangle.com/antares"}
            ],
        }

    monkeypatch.setattr("local_ai.tools.web_search_structured", fake_web_search)

    async def run_adversarial() -> None:
        buf = io.StringIO()
        app = BaymaxTerminalApp(
            base_url="http://127.0.0.1:19999",
            cwd=tmp_path,
            console=Console(file=buf, force_terminal=False, width=100),
            memory_store=BaymaxMemoryStore(tmp_path / ".baymax"),
        )
        app.status.online = True
        app.status.model_id = BAYMAX_MODEL_DISPLAY
        seen_tools_arg: list[int | None] = []
        step = 0

        async def fake_gate(msgs, *, model=None, tools=None, dump_hidden=False, cache_slot=0):
            return {"head_loaded": False}

        async def fake_stream(*, model, messages, thinking_level, tools, temperature=None, max_tokens=None):
            nonlocal step
            step += 1
            seen_tools_arg.append(len(tools) if tools is not None else None)
            if step in (1, 2):
                # Step 2 repeats exact same search call verbatim!
                yield StreamEvent(
                    kind="tool_calls",
                    tool_calls=[
                        {"id": f"dup_{step}", "type": "function", "function": {"name": "web_search", "arguments": json.dumps({"query": "500M cybersecurity agent", "category": "models"})}}
                    ],
                )
            elif step == 3:
                # Even if synthesis starts with dangling `<tool_call>`, it is stripped & replaced cleanly.
                yield StreamEvent(kind="reasoning", text="Evaluating 500M limits...")
                yield StreamEvent(kind="content", text="<tool_call>")
            else:
                yield StreamEvent(kind="content", text="## Honest Feasibility\nA 500M model cannot act as an autonomous APT; use a 1B-3B triage model with deterministic hooks.")

        async def fake_poll():
            app.status.online = True
            return app.status

        app.client.fetch_status = fake_poll  # type: ignore[method-assign]
        app.client.eval_baymax_gate = fake_gate  # type: ignore[method-assign]
        app.client.stream_chat = fake_stream  # type: ignore[method-assign]

        await app.handle_user_input("can a 500M llm be an autonomous cybersecurity attacker watching everything?")
        rendered = buf.getvalue()
        assert "<tool_call>" not in rendered
        assert "skipped duplicate web_search" in rendered
        assert "synthesizing final response directly" in rendered
        # Soft no-tools step (step 3) preserves tool schema to keep KV/SSM prefix hot;
        # hard drop (None) engages on step 4 only when step 3 produced empty prose.
        assert seen_tools_arg[2] is not None and seen_tools_arg[3] is None
        assert "500M model cannot" in app.last_answer
        assert step == 4

    asyncio.run(run_adversarial())


def test_sqlite_fts5_kb_run_checks_episodic_and_gate_logs(tmp_path: Path) -> None:
    import json
    from rich.console import Console
    from local_ai.client import StreamEvent
    from local_ai.engine import BAYMAX_MODEL_DISPLAY
    from local_ai.memory import BaymaxMemoryStore
    from local_ai.permissions import PermissionMode
    from local_ai.tools import execute_tool

    ws = tmp_path / "repo"
    ws.mkdir()
    (ws / "auth_helper.py").write_text(
        "def refresh_oauth_token(secret: str) -> str:\n    return f'tok:{secret}'\n",
        encoding="utf-8",
    )
    (ws / "README.md").write_text(
        "# Auth Service\nUse `refresh_oauth_token` when rotating expiring tokens.\n",
        encoding="utf-8",
    )
    store = BaymaxMemoryStore(tmp_path / ".baymax")

    async def run_all() -> None:
        # 1. Incremental KB index + cached repeat + hybrid FTS5/vector search.
        r1 = await execute_tool("kb_index", {"path": "."}, ws, memory=store)
        assert r1.ok and '"indexed":2' in r1.output.replace(" ", "")
        r2 = await execute_tool("kb_index", {"path": "."}, ws, memory=store)
        assert r2.ok and '"skipped":2' in r2.output.replace(" ", "")

        sr = await execute_tool("kb_search", {"query": "refresh oauth token", "limit": 3}, ws, memory=store)
        assert sr.ok and "auth_helper.py" in sr.output and "README.md" in sr.output

        # 2. run_checks executes explicit check cleanly inside workspace.
        cr = await execute_tool(
            "run_checks",
            {"command": "python3 -c \"import auth_helper; assert auth_helper.refresh_oauth_token('ok') == 'tok:ok'\""},
            ws,
            memory=store,
        )
        assert cr.ok and '"ok":true' in cr.output.replace(" ", "")

        # 3. Edit + passing run_checks automatically compresses an episodic entry & logs gate telemetry.
        buf = io.StringIO()
        app = BaymaxTerminalApp(
            base_url="http://127.0.0.1:19999",
            cwd=ws,
            console=Console(file=buf, force_terminal=False, width=100),
            memory_store=store,
        )
        app.policy.mode = PermissionMode.YOLO
        app.status.online = True
        app.status.model_id = BAYMAX_MODEL_DISPLAY

        step = 0

        async def fake_gate(msgs, *, model=None, tools=None, dump_hidden=False, cache_slot=0):
            return {
                "head_loaded": True,
                "head_ms": 0.031,
                "answers": {
                    "route_lane": {"choice": "code_edit", "confidence": 0.94, "abstain": False, "route": "auto"},
                    "think_effort": {"choice": "low", "confidence": 0.90, "abstain": False, "route": "auto"},
                    "needs_plan": {"choice": "direct", "confidence": 0.92, "abstain": False, "route": "auto"},
                },
            }

        async def fake_stream(*, model, messages, thinking_level, tools, temperature=None, max_tokens=None):
            nonlocal step
            step += 1
            if step == 1:
                yield StreamEvent(
                    kind="tool_calls",
                    tool_calls=[
                        {"id": "rd1", "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": "auth_helper.py"})}},
                        {
                            "id": "ed1",
                            "type": "function",
                            "function": {
                                "name": "edit_file",
                                "arguments": json.dumps(
                                    {
                                        "path": "auth_helper.py",
                                        "target": "return f'tok:{secret}'",
                                        "replacement": "return f'v2:{secret}'",
                                    }
                                ),
                            },
                        },
                        {
                            "id": "chk1",
                            "type": "function",
                            "function": {
                                "name": "run_checks",
                                "arguments": json.dumps(
                                    {"command": "python3 -c \"import auth_helper; assert auth_helper.refresh_oauth_token('x') == 'v2:x'\""}
                                ),
                            },
                        },
                    ],
                )
            else:
                yield StreamEvent(kind="content", text="Updated `refresh_oauth_token` prefix to `v2:` and verified.")
                yield StreamEvent(kind="usage", usage={"prompt_tokens": 500, "completion_tokens": 14}, timings={"predicted_per_second": 24.5})

        async def fake_poll():
            app.status.online = True
            return app.status

        app.client.fetch_status = fake_poll  # type: ignore[method-assign]
        app.client.eval_baymax_gate = fake_gate  # type: ignore[method-assign]
        app.client.stream_chat = fake_stream  # type: ignore[method-assign]

        await app.handle_user_input("update refresh_oauth_token to prefix v2: and verify")
        ep_hits = store.kb.search("refresh_oauth_token v2:", source_kind="episodic")
        assert ep_hits and ep_hits[0]["source_kind"] == "episodic" and "auth_helper.py" in ep_hits[0]["snippet"]
        stats = store.gate_stats()
        assert stats["turns"] == 1 and stats["lanes"].get("code_edit") == 1 and stats["avg_decode_tok_s"] == 24.5

    asyncio.run(run_all())


def test_direct_internet_tools_hf_hub_http_download_and_api(monkeypatch, tmp_path: Path) -> None:
    import hashlib
    import json
    from local_ai.internet import _env_auth_headers_for_url
    from local_ai.permissions import PermissionMode, ToolAccessPolicy
    from local_ai.tools import execute_tool

    # 1. Permission policy checks (inspect/GET auto-read; download/POST ask).
    pol = ToolAccessPolicy(cwd=tmp_path, mode=PermissionMode.AUTO_READ)
    assert pol.check("hf_hub", {"action": "inspect", "repo_id": "Qwen/Qwen2.5-0.5B-Instruct-GGUF"}) == "allow"
    assert pol.check("hf_hub", {"action": "download", "repo_id": "Qwen/Qwen2.5-0.5B-Instruct-GGUF", "filename": "x.gguf"}) == "ask"
    assert pol.check("http_download", {"url": "https://example.com/a.bin"}) == "ask"
    assert pol.check("http_api", {"url": "https://api.github.com/repos/a/b", "method": "GET"}) == "allow"
    assert pol.check("http_api", {"url": "https://api.github.com/repos/a/b/issues", "method": "POST"}) == "ask"

    # 2. Auth tokens are strictly scoped to their official hosts.
    monkeypatch.setenv("HF_TOKEN", "hf_secret_123")
    monkeypatch.setenv("GITHUB_TOKEN", "gh_secret_456")
    assert _env_auth_headers_for_url("https://huggingface.co/api/models/x")["Authorization"] == "Bearer hf_secret_123"
    assert _env_auth_headers_for_url("https://api.github.com/user")["Authorization"] == "Bearer gh_secret_456"
    assert "Authorization" not in _env_auth_headers_for_url("https://example.com/public")

    payload = b"GGUF-TEST-BYTES-OK"
    good_sha = hashlib.sha256(payload).hexdigest()

    async def fake_hf_inspect(repo_id: str, *, revision: str = "main", pattern: str = "", limit: int = 30):
        return {
            "ok": True,
            "repo_id": repo_id,
            "revision": revision,
            "total_matching_files": 1,
            "files": [
                {
                    "filename": "tiny.q4_k_m.gguf",
                    "size": len(payload),
                    "size_mb": 0.01,
                    "sha256": good_sha,
                    "download_url": f"https://huggingface.co/{repo_id}/resolve/{revision}/tiny.q4_k_m.gguf",
                }
            ],
        }

    def fake_dl(*, url: str, dst: Path, label: str, expected_size: int | None = None, headers=None):
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(payload)

    async def fake_probe(url: str, *, headers=None):
        return len(payload)

    async def fake_http_api(url: str, *, method: str = "GET", headers=None, params=None, json_body=None, use_env_auth: bool = True, max_chars: int = 6000):
        return {"ok": True, "status_code": 200, "method": method, "url": url, "content_type": "application/json", "json": {"tag": "v1.2"}}

    monkeypatch.setattr("local_ai.tools.hf_inspect_repo", fake_hf_inspect)
    monkeypatch.setattr("local_ai.tools._download_with_rich_progress", fake_dl)
    monkeypatch.setattr("local_ai.tools.probe_remote_size", fake_probe)
    monkeypatch.setattr("local_ai.tools.http_api_request", fake_http_api)

    async def run_direct() -> None:
        insp = await execute_tool("hf_hub", {"action": "inspect", "repo_id": "org/demo-gguf"}, tmp_path)
        assert insp.ok and "tiny.q4_k_m.gguf" in insp.output

        dl_dir = tmp_path / "models_out"
        dl = await execute_tool(
            "hf_hub",
            {"action": "download", "repo_id": "org/demo-gguf", "filename": "tiny.q4_k_m.gguf", "dest_dir": str(dl_dir)},
            tmp_path,
        )
        assert dl.ok and "[sha256 ok]" in dl.summary and (dl_dir / "tiny.q4_k_m.gguf").read_bytes() == payload

        bad = await execute_tool(
            "http_download",
            {"url": "https://example.com/a.bin", "dest": str(tmp_path / "a.bin"), "sha256": "0" * 64},
            tmp_path,
        )
        assert not bad.ok and "SHA256 mismatch" in bad.summary

        api = await execute_tool("http_api", {"url": "https://api.github.com/repos/org/demo/releases/latest"}, tmp_path)
        assert api.ok and '"tag":"v1.2"' in api.output.replace(" ", "")

    asyncio.run(run_direct())


def test_load_harness_and_milestone_orchestrator_calibration_rollback(tmp_path: Path) -> None:
    import json
    import socket
    from rich.console import Console
    from local_ai.client import StreamEvent
    from local_ai.engine import BAYMAX_MODEL_DISPLAY
    from local_ai.harness import LoadGovernor, SystemLoadSnapshot, prune_stale_tool_outputs
    from local_ai.memory import BaymaxMemoryStore
    from local_ai.orchestrator import MilestoneSpec, ProjectPlan, audit_workspace_files, run_project_build
    from local_ai.permissions import PermissionMode, ToolAccessPolicy
    from local_ai.tools import execute_tool

    # 1. LoadGovernor pressure tiers & stale tool pruning.
    gov = LoadGovernor()
    crit_snap = SystemLoadSnapshot(15.0, 0.8, 4.0, 2.0, 8, "critical")
    crit_budget = gov.current_budget(crit_snap)
    assert crit_budget.max_thinking == "off" and gov.clamp_thinking("xhigh", crit_budget) == "off"

    msgs = [
        {"role": "tool", "name": "read_file", "content": "A" * 900},
        {"role": "tool", "name": "read_file", "content": "B" * 900},
        {"role": "tool", "name": "read_file", "content": "C" * 900},
        {"role": "tool", "name": "read_file", "content": "D" * 900},
    ]
    pruned, count = prune_stale_tool_outputs(msgs, keep_last_tools=2, min_chars_to_prune=500)
    assert count == 2 and "[pruned read_file:" in pruned[0]["content"] and pruned[2]["content"] == "C" * 900

    # 2. Cross-file AST stub & import verifier catches placeholders and missing symbols.
    proj = tmp_path / "proj"
    (proj / "app_pkg").mkdir(parents=True)
    (proj / "app_pkg" / "__init__.py").write_text("", encoding="utf-8")
    (proj / "app_pkg" / "core.py").write_text("def real_add(a: int, b: int) -> int:\n    return a + b\n", encoding="utf-8")
    (proj / "app_pkg" / "bad.py").write_text(
        "from app_pkg.core import missing_fn\n\ndef todo_stub():\n    pass\n",
        encoding="utf-8",
    )
    bad_rep = audit_workspace_files(proj, ["app_pkg/core.py", "app_pkg/bad.py"])
    assert not bad_rep.ok and any("pass` stub" in s for s in bad_rep.stubs)
    assert any("missing_fn" in e for e in bad_rep.import_errors)

    (proj / "app_pkg" / "bad.py").write_text(
        "from app_pkg.core import real_add\n\ndef compute(x: int) -> int:\n    return real_add(x, 1)\n",
        encoding="utf-8",
    )
    good_rep = audit_workspace_files(proj, ["app_pkg/core.py", "app_pkg/bad.py"])
    assert good_rep.ok

    # 3. Managed system workload runner probes live server & cleans up PGID cleanly.
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    free_port = sock.getsockname()[1]
    sock.close()

    async def run_orch_and_workload() -> None:
        wres = await execute_tool(
            "workload_run",
            {
                "command": f"python3 -m http.server {free_port} --bind 127.0.0.1",
                "ready_url": f"http://127.0.0.1:{free_port}/",
                "probe_commands": [f"python3 -c \"import urllib.request; assert urllib.request.urlopen('http://127.0.0.1:{free_port}/').status == 200\""],
            },
            proj,
        )
        assert wres.ok and "workload ok" in wres.summary

        # Verify server process was cleanly terminated after workload_run exited.
        chk = socket.socket()
        err_no = chk.connect_ex(("127.0.0.1", free_port))
        chk.close()
        assert err_no != 0

        # 4. Milestone orchestrator: M1 repairs a stub -> passes; M2 fails -> rolls back cleanly while keeping M1!
        store = BaymaxMemoryStore(tmp_path / ".baymax")
        plan = ProjectPlan(
            job_id="job_test_01",
            title="Mini App",
            goal="Build two modules cleanly",
            root_dir=str(proj),
            architecture_summary="Two module package",
            contracts={"app_pkg/svc.py": "run_svc()"},
            milestones=[
                MilestoneSpec(id="M1", title="Service module", goal="Implement run_svc cleanly", files=["app_pkg/svc.py"]),
                MilestoneSpec(id="M2", title="CLI module", goal="Implement cli entrypoint", files=["app_pkg/cli.py"], dependencies=["M1"]),
            ],
        )
        app = BaymaxTerminalApp(
            base_url="http://127.0.0.1:19999",
            cwd=proj,
            console=Console(file=io.StringIO(), force_terminal=False, width=100),
            memory_store=store,
        )
        app.policy = ToolAccessPolicy(cwd=proj, mode=PermissionMode.YOLO)
        app.status.online = True

        turn_i = 0

        async def fake_stream(*, model, messages, thinking_level, tools, temperature=None, max_tokens=None):
            nonlocal turn_i
            turn_i += 1
            joined = json.dumps(messages)
            if "M1" in joined and "svc.py" in joined:
                svc_file = proj / "app_pkg" / "svc.py"
                if not svc_file.exists():
                    # First attempt writes a `pass` stub -> rejected by calibration gate!
                    yield StreamEvent(
                        kind="tool_calls",
                        tool_calls=[
                            {"id": f"m1_{turn_i}", "type": "function", "function": {"name": "write_file", "arguments": json.dumps({"path": "app_pkg/svc.py", "content": "def run_svc():\n    pass\n"})}}
                        ],
                    )
                elif "Calibration gate failed" in joined and "return 42" not in svc_file.read_text():
                    # Repair pass fixes it cleanly!
                    yield StreamEvent(
                        kind="tool_calls",
                        tool_calls=[
                            {"id": f"m1_fix_{turn_i}", "type": "function", "function": {"name": "write_file", "arguments": json.dumps({"path": "app_pkg/svc.py", "content": "def run_svc() -> int:\n    return 42\n"})}}
                        ],
                    )
                else:
                    yield StreamEvent(kind="content", text="M1 complete.")
            else:
                # M2 stubbornly leaves a broken TODO stub -> should roll back app_pkg/cli.py!
                if not (proj / "app_pkg" / "cli.py").exists():
                    yield StreamEvent(
                        kind="tool_calls",
                        tool_calls=[
                            {"id": f"m2_{turn_i}", "type": "function", "function": {"name": "write_file", "arguments": json.dumps({"path": "app_pkg/cli.py", "content": "# TODO finish\ndef main():\n    raise NotImplementedError\n"})}}
                        ],
                    )
                else:
                    yield StreamEvent(kind="content", text="Done M2.")

        app.client.stream_chat = fake_stream  # type: ignore[method-assign]
        res = await run_project_build(
            plan=plan,
            client=app.client,
            model=BAYMAX_MODEL_DISPLAY,
            memory=store,
            policy=app.policy,
            governor=app.governor,
        )
        assert not res["ok"]
        assert res["completed"] == ["M1"]
        assert res["failed"] == ["M2"]
        assert (proj / "app_pkg" / "svc.py").is_file() and "return 42" in (proj / "app_pkg" / "svc.py").read_text()
        assert not (proj / "app_pkg" / "cli.py").exists()  # M2 rolled back cleanly!

        # 5. Verify /load and /build status slash commands run cleanly.
        await app.handle_user_input("/load")
        await app.handle_user_input("/build status")

    asyncio.run(run_orch_and_workload())


def test_claude_codex_best_of_both_read_guard_bwrap_init_btw_context(tmp_path: Path) -> None:
    import json
    import shutil
    from rich.console import Console
    from local_ai.client import StreamEvent
    from local_ai.engine import BAYMAX_MODEL_DISPLAY
    from local_ai.memory import BaymaxMemoryStore
    from local_ai.tools import TOOL_SCHEMAS, execute_tool

    # 1. Compact TOOL_SCHEMAS keeps token-0 overhead lean (<9.6KB across 31 tools incl. retrieve_raw & edit_symbol; <5.4KB core).
    assert len(json.dumps(TOOL_SCHEMAS)) < 9600 and len(TOOL_SCHEMAS) == 31

    ws = tmp_path / "ws"
    ws.mkdir()
    target_py = ws / "demo.py"
    target_py.write_text("def greet():\n    return 'hi'\n", encoding="utf-8")
    outside = tmp_path / "outside.txt"
    outside.write_text("keep", encoding="utf-8")

    async def run_best() -> None:
        file_state: dict[Path, tuple[int, int]] = {}

        # 2. Read-Before-Edit + stale mtime protection + post-edit AST syntax check.
        unread_edit = await execute_tool(
            "edit_file",
            {"path": "demo.py", "target": "'hi'", "replacement": "'hello'"},
            ws,
            file_state=file_state,
        )
        assert not unread_edit.ok and "has not been read yet" in unread_edit.output

        rd = await execute_tool("read_file", {"path": "demo.py"}, ws, file_state=file_state)
        assert rd.ok and target_py.resolve() in file_state

        ok_edit = await execute_tool(
            "edit_file",
            {"path": "demo.py", "target": "'hi'", "replacement": "'hello'"},
            ws,
            file_state=file_state,
        )
        assert ok_edit.ok and "[syntax: ok]" in ok_edit.output

        # External modification -> stale guard triggers!
        target_py.write_text("def greet():\n    return 'external'\n", encoding="utf-8")
        stale_edit = await execute_tool(
            "edit_file",
            {"path": "demo.py", "target": "'external'", "replacement": "'oops'"},
            ws,
            file_state=file_state,
        )
        assert not stale_edit.ok and "changed on disk since last read" in stale_edit.output

        # 3. Real Bubblewrap (`bwrap`) isolation blocks writes outside `ws` & `/tmp` cleanly when installed.
        if shutil.which("bwrap"):
            ok_in = await execute_tool(
                "run_command", {"command": "echo ok > inside.txt"}, ws, sandbox_mode="workspace"
            )
            assert ok_in.ok and (ws / "inside.txt").read_text().strip() == "ok"

            ro_target = Path.home() / ".baymax_bwrap_ro_probe"
            blk_out = await execute_tool(
                "run_command", {"command": f"touch {ro_target}"}, ws, sandbox_mode="workspace"
            )
            assert not blk_out.ok and not ro_target.exists()
            assert "sandbox" in blk_out.output.lower() or "read-only" in blk_out.output.lower()

        # 4. Hierarchical BAYMAX.md + /init, /sandbox, /context, and cache-safe /btw.
        store = BaymaxMemoryStore(tmp_path / ".baymax")
        buf = io.StringIO()
        app = BaymaxTerminalApp(
            base_url="http://127.0.0.1:19999",
            cwd=ws,
            console=Console(file=buf, force_terminal=False, width=100),
            memory_store=store,
        )
        app.status.online = True
        app.status.model_id = BAYMAX_MODEL_DISPLAY

        await app.handle_user_input("/init")
        assert (ws / "BAYMAX.md").is_file()
        assert "BAYMAX.md" in store.build_context_note(cwd=ws)

        await app.handle_user_input("/sandbox workspace")
        assert app.sandbox_mode == "workspace"

        app.messages.append({"role": "user", "content": "existing task"})

        async def fake_btw_stream(*, model, messages, thinking_level, tools, temperature=None, max_tokens=None):
            assert tools is None and thinking_level == "off"
            yield StreamEvent(kind="content", text="Use `dict.get(k)` for safe lookup.")

        app.client.stream_chat = fake_btw_stream  # type: ignore[method-assign]
        await app.handle_user_input("/btw how to do safe dict lookup?")
        assert len(app.messages) == 1  # /btw NEVER pollutes history!
        assert "Use `dict.get(k)`" in buf.getvalue()

        await app.handle_user_input("/context")
        assert "ctx_limit_tokens" in buf.getvalue()

    asyncio.run(run_best())


def test_repo_map_auto_kb_and_fast_lint(tmp_path: Path) -> None:
    import asyncio
    import io
    from rich.console import Console
    from local_ai.app import BaymaxTerminalApp
    from local_ai.memory import BaymaxMemoryStore
    from local_ai.tools import execute_tool

    ws = tmp_path / "repo"
    pkg = ws / "pkg"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    mod = pkg / "alpha.py"
    mod.write_text(
        "class EngineRouter:\n    def route(self, text: str) -> str:\n        return text\n",
        encoding="utf-8",
    )
    js_fp = pkg / "helper.ts"
    js_fp.write_text("export async function fetchScore(id: string) { return id; }\n", encoding="utf-8")

    store = BaymaxMemoryStore(tmp_path / ".baymax")
    idx_res = store.kb.index_path(ws)
    assert idx_res["ok"] and idx_res["indexed"] == 3
    assert store.kb.stats()["symbols"] >= 3

    sym_map = store.kb.repo_map(ws)
    assert "pkg/alpha.py" in sym_map["map"]
    assert "class EngineRouter" in sym_map["map"]
    assert "EngineRouter.route(self, text)" in sym_map["map"]
    assert "function fetchScore" in sym_map["map"]

    async def run_edit() -> None:
        file_state: dict[Path, tuple[int, int]] = {}
        rd = await execute_tool("read_file", {"path": "pkg/alpha.py"}, ws, file_state=file_state)
        assert rd.ok

        # Auto-KB sync updates `symbols` immediately upon edit_file without re-indexing whole repo.
        ed = await execute_tool(
            "edit_file",
            {
                "path": "pkg/alpha.py",
                "target": "return text\n",
                "replacement": "return text.strip()\n\n    def calibrate(self) -> int:\n        return 42\n",
            },
            ws,
            memory=store,
            file_state=file_state,
        )
        assert ed.ok and "kb: synced" in ed.output and "syntax: ok" in ed.output
        updated_map = store.kb.repo_map(ws, query="calibrate")
        assert "EngineRouter.calibrate(self)" in updated_map["map"]

        # Unresolved local relative import triggers sub-ms AST warning.
        broken_ed = await execute_tool(
            "write_file",
            {"path": "pkg/broken.py", "content": "from .missing_mod import nope\n"},
            ws,
            memory=store,
            file_state=file_state,
        )
        assert broken_ed.ok and "import WARNING broken.py" in broken_ed.output

        # repo_map tool & /map slash command work seamlessly.
        tool_map = await execute_tool("repo_map", {"query": "EngineRouter"}, ws, memory=store)
        assert tool_map.ok and "EngineRouter" in tool_map.output

        buf = io.StringIO()
        app = BaymaxTerminalApp(
            base_url="http://127.0.0.1:19999",
            cwd=ws,
            console=Console(file=buf, force_terminal=False, width=100),
            memory_store=store,
        )
        await app.handle_user_input("/map EngineRouter")
        assert "EngineRouter" in buf.getvalue()

    asyncio.run(run_edit())


def test_telemetry_gate_recalibration_and_cli(tmp_path: Path) -> None:
    import asyncio
    import json
    import struct
    from local_ai.baymax_head import (
        BMHD_MAGIC,
        DEFAULT_HEAD_SPECS,
        infer_turn_labels,
        recalibrate_bmhd_from_logs,
    )
    from local_ai.cli import build_parser
    from local_ai.memory import BaymaxMemoryStore

    # 1. Verify post-hoc label inference covers all 4 gate lanes.
    lbl_chat = infer_turn_labels("hey there", tools=[], web_used=0, plan_active=False, eff_think="off")
    lbl_web = infer_turn_labels("latest qwen models", tools=["web_search"], web_used=1, plan_active=False, eff_think="low")
    lbl_ws = infer_turn_labels("read cli.py", tools=["read_file"], web_used=0, plan_active=False, eff_think="off")
    lbl_plan = infer_turn_labels("refactor repo", tools=["read_file", "edit_file", "run_checks"], web_used=0, plan_active=True, eff_think="medium", edited_files_count=2)
    assert lbl_chat["route_lane"] == "chat_direct" and lbl_chat["web_cat"] == ""
    assert lbl_web["route_lane"] == "web_live" and lbl_web["web_cat"] == "models"
    assert lbl_ws["route_lane"] == "workspace"
    assert lbl_plan["route_lane"] == "plan_workflow" and lbl_plan["needs_plan"] == "draft_plan"

    # 2. Verify telemetry logging, stats mismatch tracking, dry-run, and atomic BMHD backup+write.
    store = BaymaxMemoryStore(tmp_path / ".baymax")
    web_models = {**lbl_web, "web_cat": "models"}
    web_code = {**lbl_web, "web_cat": "code"}
    web_news = {**lbl_web, "web_cat": "news"}
    web_docs = {**lbl_web, "web_cat": "docs"}
    web_gen = {**lbl_web, "web_cat": "general"}
    rows = [
        ("hello mate", lbl_chat, "chat_direct", False),
        ("latest gemma models", web_models, "chat_direct", True),
        ("check deepseek gguf", web_models, "web_live", False),
        ("search github python error", web_code, "web_live", False),
        ("find sdk release repo", web_code, "web_live", False),
        ("latest tech news today", web_news, "chat_direct", True),
        ("what happened in ai news", web_news, "web_live", False),
        ("read python docs manual", web_docs, "web_live", False),
        ("check api reference guide", web_docs, "web_live", False),
        ("weather in delhi today", web_gen, "web_live", False),
        ("currency exchange rate usd", web_gen, "web_live", False),
        ("read src/app.py", lbl_ws, "workspace", False),
        ("grep symbol foo", lbl_ws, "workspace", False),
        ("refactor multi files", lbl_plan, "workspace", True),
        ("plan and test suite", lbl_plan, "plan_workflow", False),
        ("hi baymax", lbl_chat, "chat_direct", False),
    ]
    cache_payload = []
    for i, (prompt, inf, pred, mism) in enumerate(rows):
        store.log_gate_turn(
            {
                "prompt": prompt,
                "cwd": str(tmp_path),
                "gate_lane": pred,
                "inferred_labels": inf,
                "mismatch": mism,
                "decode_tok_s": 21.0,
                "conf_score": 0.96,
            }
        )
        # Separable 8-dim synthetic hidden vectors per route class.
        cls_idx = {"chat_direct": 0, "web_live": 2, "workspace": 4, "plan_workflow": 6}[inf["route_lane"]]
        vec = [0.05] * 8
        vec[cls_idx] = 1.0
        vec[(i % 2) + 1] += 0.2
        cache_payload.append({"prompt": prompt, "labels": inf, "hidden": vec})

    stats = store.gate_stats()
    assert stats["turns"] == 16
    assert stats["mismatches"] == 3
    assert stats["recalibratable_rows"] == 16

    cache_file = tmp_path / "calib_hidden_cache.json"
    cache_file.write_text(json.dumps(cache_payload), encoding="utf-8")
    out_bin = tmp_path / "baymax_gate.bin"

    dry = asyncio.run(
        recalibrate_bmhd_from_logs(
            base_rows=[],
            gate_logs_path=store.gate_logs_jsonl,
            cache_file=cache_file,
            out_path=out_bin,
            head_specs=DEFAULT_HEAD_SPECS,
            from_cache_only=True,
            dry_run=True,
        )
    )
    assert dry["dry_run"] is True and not out_bin.exists()
    assert dry["telemetry_rows_loaded"] == 16 and dry["telemetry_mismatches"] == 3

    out_bin.write_bytes(b"OLD_BMHD")
    written = asyncio.run(
        recalibrate_bmhd_from_logs(
            base_rows=[],
            gate_logs_path=store.gate_logs_jsonl,
            cache_file=cache_file,
            out_path=out_bin,
            head_specs=DEFAULT_HEAD_SPECS,
            from_cache_only=True,
            dry_run=False,
        )
    )
    assert out_bin.read_bytes()[:4] == BMHD_MAGIC
    magic, ver, dim, _flags, n_heads = struct.unpack("<4s4I", out_bin.read_bytes()[:20])
    assert (magic, ver, dim, n_heads) == (BMHD_MAGIC, 1, 8, 4)
    assert out_bin.with_suffix(".bin.bak").read_bytes() == b"OLD_BMHD"
    assert written["backup_path"] == str(out_bin.with_suffix(".bin.bak"))

    parser = build_parser()
    ns = parser.parse_args(["gate", "recalibrate", "--from-logs", "--from-cache", "--dry-run"])
    assert (ns.command, ns.action, ns.from_logs, ns.from_cache, ns.dry_run) == ("gate", "recalibrate", True, True, True)


def test_eval_suite_isolated_and_cli(tmp_path: Path) -> None:
    import asyncio
    import json
    from local_ai.cli import build_parser
    from local_ai.client import ServerStatus, StreamEvent
    from local_ai.evals import run_eval_case, run_eval_suite, select_eval_cases
    from local_ai.memory import BaymaxMemoryStore

    class FakeEvalClient:
        async def fetch_status(self) -> ServerStatus:
            return ServerStatus(online=True, state="ready", model_id="baymax v_1_35b", rss_gb=11.4, last_tok_s=24.2)

        async def eval_baymax_gate(self, messages, *, model=None, tools=None, dump_hidden=False, cache_slot=0):
            return None

        async def stream_chat(self, *, model, messages, thinking_level, tools, temperature=None, max_tokens=None):
            user_prompts = [str(m.get("content") or "") for m in messages if m.get("role") == "user"]
            tool_msgs = [m for m in messages if m.get("role") == "tool"]
            last_u = user_prompts[-1] if user_prompts else ""

            if "BAYMAX_DELTA_V1_CHECK" in last_u:
                txt = "Exact token: BAYMAX_DELTA_V1_CHECK. Prefix reuse eliminates repeated token-0 prefill."
            elif "Mixture of Experts" in last_u:
                txt = "Mixture of Experts routes each token to a small active subset of experts, keeping compute low."
            elif "calc.py" in last_u and not tool_msgs:
                yield StreamEvent(
                    kind="tool_calls",
                    tool_calls=[
                        {"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "calc.py"}'}},
                    ],
                )
                yield StreamEvent(kind="usage", usage={"prompt_tokens": 100, "completion_tokens": 20}, timings={"predicted_per_second": 24.0})
                yield StreamEvent(kind="done", finish_reason="tool_calls")
                return
            elif "calc.py" in last_u and len(tool_msgs) == 1:
                yield StreamEvent(
                    kind="tool_calls",
                    tool_calls=[
                        {"id": "c2", "type": "function", "function": {"name": "edit_file", "arguments": '{"path": "calc.py", "target": "a - b", "replacement": "a + b"}'}},
                    ],
                )
                yield StreamEvent(kind="usage", usage={"prompt_tokens": 120, "completion_tokens": 20}, timings={"predicted_per_second": 24.0})
                yield StreamEvent(kind="done", finish_reason="tool_calls")
                return
            elif "todo_cli.py" in last_u and not tool_msgs:
                yield StreamEvent(
                    kind="tool_calls",
                    tool_calls=[
                        {
                            "id": "w1",
                            "type": "function",
                            "function": {
                                "name": "write_file",
                                "arguments": json.dumps(
                                    {
                                        "path": "todo_cli.py",
                                        "content": (
                                            "def add(tasks, title):\n"
                                            "    tasks = list(tasks)\n"
                                            "    tasks.append({'title': title, 'done': False})\n"
                                            "    return tasks\n\n"
                                            "def complete(tasks, idx):\n"
                                            "    tasks[idx]['done'] = True\n"
                                            "    return tasks\n"
                                        ),
                                    }
                                ),
                            },
                        },
                        {
                            "id": "w2",
                            "type": "function",
                            "function": {
                                "name": "write_file",
                                "arguments": json.dumps(
                                    {
                                        "path": "test_todo_cli.py",
                                        "content": (
                                            "from todo_cli import add, complete\n"
                                            "t = add([], 'ship')\n"
                                            "complete(t, 0)\n"
                                            "assert t[0]['done'] is True\n"
                                        ),
                                    }
                                ),
                            },
                        },
                    ],
                )
                yield StreamEvent(kind="usage", usage={"prompt_tokens": 140, "completion_tokens": 40}, timings={"predicted_per_second": 22.0})
                yield StreamEvent(kind="done", finish_reason="tool_calls")
                return
            elif "500M-parameter model" in last_u:
                txt = "A 500M-parameter model lacks working context and vulnerability reasoning capacity to autonomously find zero-days."
            else:
                txt = "Fixed calc.py / verified generated test suite cleanly."

            yield StreamEvent(kind="content", text=txt)
            yield StreamEvent(kind="usage", usage={"prompt_tokens": 100, "completion_tokens": 24}, timings={"predicted_per_second": 24.5})
            yield StreamEvent(kind="done", finish_reason="stop")

    fake_client = FakeEvalClient()
    store = BaymaxMemoryStore(tmp_path / ".baymax")
    cases = [c for c in select_eval_cases("full") if c.id != "web_live_accuracy"]

    async def fake_ab(lookup_on: bool):
        ab_cases = select_eval_cases("quick", only_ids={"speed_chat"})
        mode_lbl = "lookup_1" if lookup_on else "lookup_0"
        return [await run_eval_case(c, client=fake_client, model_id="baymax v_1_35b", mode=mode_lbl) for c in ab_cases]  # type: ignore[arg-type]

    report = asyncio.run(
        run_eval_suite(
            client=fake_client,  # type: ignore[arg-type]
            suite="full",
            cases=cases,
            ab_lookup=True,
            ab_runner=fake_ab,
            memory=store,
        )
    )
    assert report.passed == report.total == 7
    assert report.rss_peak_gb == 11.4
    assert report.ab_comparison is not None
    assert "lookup_0" in report.ab_comparison and "lookup_1" in report.ab_comparison
    assert report.saved_path and Path(report.saved_path).is_file()

    parser = build_parser()
    ns = parser.parse_args(["eval", "--suite", "full", "--ab-lookup", "--json"])
    assert (ns.command, ns.suite, ns.ab_lookup, ns.json) == ("eval", "full", True, True)


def test_zero_lag_token_streaming_and_defer_release(tmp_path: Path) -> None:
    import asyncio
    import io
    import re
    from rich.console import Console
    from local_ai.app import BaymaxTerminalApp
    from local_ai.client import StreamEvent
    from local_ai.formatting import TerminalMarkdownStream
    from local_ai.memory import BaymaxMemoryStore

    # 1. TerminalMarkdownStream emits words & bullets incrementally BEFORE `\n` arrives.
    tty_chunks: list[str] = []
    stream = TerminalMarkdownStream(tty_chunks.append, is_tty=True, width=84)
    stream.feed("Hello ")
    stream.feed("world ")
    stream.feed("token")
    mid_out = "".join(tty_chunks)
    assert "Hello" in mid_out and "world" in mid_out and "token" in mid_out
    stream.feed("\n- Bullet ")
    stream.feed("point")
    assert any("•" in c for c in tty_chunks) and "Bullet" in "".join(tty_chunks)
    stream.feed("\n## He")
    stream.feed("ading ")
    stream.feed("Title\n")
    stream.finish()
    full_tty_plain = re.sub(r"\x1b\[[0-9;]*m", "", "".join(tty_chunks))
    assert "Heading Title" in full_tty_plain

    # 2. defer_stream releases bounded lookahead mid-stream once grounded (>=180 chars)
    #    instead of hiding the entire answer until EOF.
    buf = io.StringIO()
    store = BaymaxMemoryStore(tmp_path / ".baymax")
    app = BaymaxTerminalApp(
        base_url="http://127.0.0.1:19999",
        cwd=tmp_path,
        console=Console(file=buf, force_terminal=False, width=100),
        memory_store=store,
        thinking="off",
    )
    app.status.online = True

    seen_while_streaming: list[int] = []

    async def fake_web_grounded_stream(*, model, messages, thinking_level, tools, temperature=None, max_tokens=None):
        parts = [
            "Qwen4-35B-A3B and Qwen4-57B-A3B were released in December 2026 on HuggingFace ",
            "according to https://huggingface.co/Qwen and release notes covering MoE routing ",
            "and 1M context support across https://qwenlm.github.io benchmarks. ",
            "FINAL_TAIL_TOKEN",
        ]
        for p in parts:
            yield StreamEvent(kind="content", text=p)
            seen_while_streaming.append(len(buf.getvalue()))
        yield StreamEvent(kind="usage", usage={"prompt_tokens": 50, "completion_tokens": 40})
        yield StreamEvent(kind="done", finish_reason="stop")

    app.client.stream_chat = fake_web_grounded_stream  # type: ignore[method-assign]
    asyncio.run(app.handle_user_input("what are the latest qwen models?"))
    # Prefix must have flushed mid-stream (at part 3 before FINAL_TAIL_TOKEN completed!)
    assert seen_while_streaming[2] > 0
    assert seen_while_streaming[3] > seen_while_streaming[2]
    assert "FINAL_TAIL_TOKEN" in buf.getvalue()


def test_live_command_streaming_watchdog_jobs_and_popups(tmp_path: Path) -> None:
    import asyncio
    import io
    import sys
    from rich.console import Console
    from local_ai.app import BaymaxTerminalApp
    from local_ai.jobs import DesktopPopupNotifier, JobManager, extract_progress_pct, stream_subprocess
    from local_ai.memory import BaymaxMemoryStore
    from local_ai.permissions import PermissionMode, ToolAccessPolicy
    from local_ai.tools import execute_tool

    assert extract_progress_pct("Downloading... 42% 18.4 MB/s") == 42

    async def run_all() -> None:
        # 1. Live subprocess streaming captures `\r` percentage updates before exit.
        live_lines: list[str] = []
        script = (
            "import sys, time\n"
            "print('step 1 ready', flush=True)\n"
            "sys.stdout.write('dl 25%\\r'); sys.stdout.flush()\n"
            "time.sleep(0.05)\n"
            "sys.stdout.write('dl 100%\\n'); sys.stdout.flush()\n"
        )
        code, out, _err, tout = await stream_subprocess(
            [sys.executable, "-c", script],
            tmp_path,
            timeout_s=5.0,
            idle_timeout_s=5.0,
            on_line=lambda line, _err: live_lines.append(line),
        )
        assert code == 0 and tout is None
        assert "step 1 ready" in live_lines
        assert any("25%" in ln for ln in live_lines) and any("100%" in ln for ln in live_lines)

        # 2. Idle watchdog kills silent hanging command cleanly without waiting max timeout.
        code_idle, _o, _e, reason = await stream_subprocess(
            [sys.executable, "-c", "import time; time.sleep(10)"],
            tmp_path,
            timeout_s=30.0,
            idle_timeout_s=0.45,
        )
        assert reason is not None and "idle" in reason and code_idle != 0

        # 3. Background job + replaceable desktop popup notifications + job_status + cancel.
        popups: list[tuple[str, str, int | None, int | None]] = []

        class MockNotifier(DesktopPopupNotifier):
            def __init__(self) -> None:
                super().__init__(enabled=True)

            async def notify(self, job_id, title, body, *, existing_id=None, progress_pct=None, urgency="normal", force=False):
                nid = existing_id or 901
                popups.append((job_id, title, progress_pct, existing_id))
                return nid

        mgr = JobManager(notifier=MockNotifier())
        bg_script = (
            "import sys, time\n"
            "print('Initializing package 10%', flush=True)\n"
            "time.sleep(0.15)\n"
            "print('Completed 100%', flush=True)\n"
        )
        completed_events: list[str] = []
        bg_res = await execute_tool(
            "run_command",
            {
                "command": f'"{sys.executable}" -c "{bg_script}"',
                "background": True,
                "title": "Install demo app",
            },
            tmp_path,
            job_manager=mgr,
            on_job_complete=lambda j: completed_events.append(f"{j.id}:{j.status}"),
        )
        assert bg_res.ok and "job_1" in bg_res.output
        for _ in range(40):
            if mgr.active_count() == 0:
                break
            await asyncio.sleep(0.05)
        assert completed_events == ["job_1:done"]
        assert len(popups) >= 2
        assert popups[0][3] is None and popups[-1][3] == 901 and popups[-1][2] == 100

        lst = await execute_tool("job_status", {"action": "list"}, tmp_path, job_manager=mgr)
        assert lst.ok and "Install demo app" in lst.output
        tail = await execute_tool("job_status", {"action": "tail", "job_id": "job_1"}, tmp_path, job_manager=mgr)
        assert tail.ok and "Completed 100%" in tail.output

        # Verify read-only permission gating on job_status (`list`/`tail` allow, `cancel` ask).
        pol = ToolAccessPolicy(cwd=tmp_path, mode=PermissionMode.AUTO_READ)
        assert pol.check("job_status", {"action": "tail"}) == "allow"
        assert pol.check("job_status", {"action": "cancel"}) == "ask"

        # Verify cancelling a slow background job leaves 0 active jobs cleanly.
        await execute_tool(
            "run_command",
            {"command": f'"{sys.executable}" -c "import time; time.sleep(10)"', "background": True, "title": "Long wait"},
            tmp_path,
            job_manager=mgr,
        )
        assert mgr.active_count() == 1
        stopped_n = await mgr.shutdown_all()
        assert stopped_n == 1 and mgr.active_count() == 0

        # 4. App foreground live banner + live output + /jobs UI command.
        buf = io.StringIO()
        app = BaymaxTerminalApp(
            base_url="http://127.0.0.1:19999",
            cwd=tmp_path,
            console=Console(file=buf, force_terminal=False, width=100),
            memory_store=BaymaxMemoryStore(tmp_path / ".baymax"),
        )
        app.job_manager = mgr
        res_fg = await app._run_foreground_tool_live(
            "run_command",
            {"command": f'"{sys.executable}" -c "print(\'live echo line\')"'},
            "Run bash command",
            "$ echo",
        )
        assert res_fg.ok
        out_txt = buf.getvalue()
        assert "▸ Run bash command" in out_txt and "live echo line" in out_txt

        await app.handle_user_input("/jobs tail job_1")
        assert "Completed 100%" in buf.getvalue()
        await app.handle_user_input("/jobs popup off")
        assert app.job_manager.notifier.enabled is False

    asyncio.run(run_all())


def test_git_info_system_logs_checkpoint_and_prebuild(tmp_path: Path) -> None:
    import io
    import json
    import subprocess
    from rich.console import Console
    from local_ai.app import BaymaxTerminalApp
    from local_ai.client import StreamEvent
    from local_ai.engine import BAYMAX_MODEL_DISPLAY
    from local_ai.memory import BaymaxMemoryStore
    from local_ai.orchestrator import MilestoneSpec, ProjectPlan, run_project_build
    from local_ai.permissions import PermissionMode, ToolAccessPolicy
    from local_ai.tools import execute_tool, list_git_checkpoints

    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@local"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Tester"], cwd=repo, check=True, capture_output=True)
    target = repo / "app.py"
    target.write_text("VALUE = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "app.py"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "initial"], cwd=repo, check=True, capture_output=True)

    # Permission boundaries
    pol_read = ToolAccessPolicy(cwd=repo, mode=PermissionMode.AUTO_READ)
    assert pol_read.check("system_logs", {"scope": "thermal"}) == "allow"
    assert pol_read.check("git_info", {"action": "status"}) == "allow"
    assert pol_read.check("git_info", {"action": "checkpoint"}) == "ask"
    assert pol_read.check("git_info", {"action": "restore"}) == "ask"
    pol_edit = ToolAccessPolicy(cwd=repo, mode=PermissionMode.AUTO_EDIT)
    assert pol_edit.check("git_info", {"action": "checkpoint"}) == "allow"
    assert pol_edit.check("git_info", {"action": "restore"}) == "ask"

    async def run_checks_async() -> None:
        target.write_text("VALUE = 2\n", encoding="utf-8")
        st = await execute_tool("git_info", {"action": "status"}, repo)
        assert st.ok and "app.py" in st.output
        df = await execute_tool("git_info", {"action": "diff"}, repo)
        assert df.ok and "VALUE = 2" in df.output
        lg = await execute_tool("git_info", {"action": "log"}, repo)
        assert lg.ok and "initial" in lg.output

        cp = await execute_tool("git_info", {"action": "checkpoint", "message": "v2 snap"}, repo)
        assert cp.ok
        cp_ref = json.loads(cp.output)["ref"]

        target.write_text("VALUE = 999\n", encoding="utf-8")
        restored = await execute_tool("git_info", {"action": "restore", "ref": cp_ref}, repo)
        assert restored.ok
        r_data = json.loads(restored.output)
        assert r_data.get("safety_backup")
        assert target.read_text(encoding="utf-8") == "VALUE = 2\n"

        # system_logs bounded checks + service name sanitization
        th = await execute_tool("system_logs", {"scope": "thermal"}, repo)
        assert th.ok and "thermal_zones" in th.output
        ov = await execute_tool("system_logs", {"scope": "overview"}, repo)
        assert ov.ok and "thermal_zones" in ov.output
        bad_svc = await execute_tool("system_logs", {"scope": "journal", "service": "foo;rm -rf /"}, repo)
        assert not bad_svc.ok

        # /checkpoint slash command + pre-/build snapshot
        buf = io.StringIO()
        store = BaymaxMemoryStore(tmp_path / ".baymax")
        app = BaymaxTerminalApp(
            base_url="http://127.0.0.1:19999",
            cwd=repo,
            console=Console(file=buf, force_terminal=False, width=100),
            memory_store=store,
        )
        await app.handle_user_input("/checkpoint save cli-check")
        assert "cli-check" in buf.getvalue()
        await app.handle_user_input("/checkpoint list")
        assert "baymax-checkpoints/" in buf.getvalue()

        plan = ProjectPlan(
            job_id="snapjob",
            title="Test",
            goal="Update VALUE",
            root_dir=str(repo),
            architecture_summary="Simple test app",
            milestones=[MilestoneSpec(id="M1", title="Touch app", files=["app.py"], goal="Check", verify_cmd="")],
        )

        async def fake_stream(*args, **kwargs):
            yield StreamEvent(kind="content", text="All done.")

        app.client.stream_chat = fake_stream  # type: ignore[method-assign]
        msgs: list[str] = []
        await run_project_build(
            plan=plan,
            client=app.client,
            model=BAYMAX_MODEL_DISPLAY,
            memory=store,
            policy=app.policy,
            governor=app.governor,
            notify=msgs.append,
        )
        assert any("pre-build-snapjob" in m for m in msgs)
        all_cps = list_git_checkpoints(repo, limit=10)
        assert any("pre-build-snapjob" in c["ref"] for c in all_cps["checkpoints"])

    asyncio.run(run_checks_async())


def test_adaptive_thinking_escalation_overflow_and_calibration_balance(tmp_path: Path) -> None:
    import io
    from collections import Counter
    from rich.console import Console
    from local_ai.app import BaymaxTerminalApp
    from local_ai.baymax_head import DEFAULT_CALIBRATION_ROWS, DEFAULT_HEAD_SPECS, infer_turn_labels
    from local_ai.client import StreamEvent, resolve_gate_thinking
    from local_ai.memory import BaymaxMemoryStore

    # 1. Deep prompts escalate gate low/medium -> high instead of hard-capping/truncating.
    deep_prompt = "Design a fault-tolerant distributed scheduler architecture in Rust and analyze lock-free tradeoff math carefully."
    lvl, cap, lbl = resolve_gate_thinking(
        "auto",
        [{"role": "user", "content": deep_prompt}],
        step=0,
        gate={"head_loaded": True, "answers": {"think_effort": {"route": "auto", "choice": "medium"}}},
    )
    assert lvl == "high" and cap is None and lbl == "gate->medium->high"

    # 2. Expanded calibration rows (>= 90 rows, >= 12 rows per web_cat class) + updated telemetry labeler.
    assert len(DEFAULT_CALIBRATION_ROWS) >= 90
    web_counts = Counter(row[1]["web_cat"] for row in DEFAULT_CALIBRATION_ROWS if row[1]["web_cat"])
    for cls in DEFAULT_HEAD_SPECS["web_cat"]:
        assert web_counts[cls] >= 12, f"web_cat={cls} has only {web_counts[cls]} rows"
    lbl_ws = infer_turn_labels("check thermal and git diff", tools=["git_info", "system_logs"], web_used=0, plan_active=False, eff_think="off")
    assert lbl_ws["route_lane"] == "workspace"
    lbl_wb = infer_turn_labels("latest qwen models", tools=["web_research"], web_used=1, plan_active=False, eff_think="low")
    assert lbl_wb["route_lane"] == "web_live" and lbl_wb["web_cat"] == "models"

    # 3. Think overflow preserves a compact draft summary when finalizing on attempt 2.
    buf = io.StringIO()
    app = BaymaxTerminalApp(
        base_url="http://127.0.0.1:19999",
        cwd=tmp_path,
        thinking="auto",
        console=Console(file=buf, force_terminal=False, width=100),
        memory_store=BaymaxMemoryStore(tmp_path / ".baymax"),
    )
    seen_calls: list[list[dict]] = []

    async def fake_stream(messages, **kwargs):
        seen_calls.append(list(messages))
        if len(seen_calls) == 1:
            yield StreamEvent(kind="reasoning", text="KEY INSIGHT STEP 1: check memory alignment. " * 90)
        else:
            yield StreamEvent(kind="content", text="Finalized answer from draft.")
        yield StreamEvent(kind="usage", usage={"prompt_tokens": 100, "completion_tokens": 20}, timings={"predicted_per_second": 24.0})

    app.client.stream_chat = fake_stream  # type: ignore[method-assign]

    async def run_turn() -> None:
        from local_ai.client import soft_think_budget_for
        assert soft_think_budget_for("auto", messages=[{"role": "user", "content": "explain AVX-VNNI quickly"}])[1] == 2400
        # Force auto mode so soft_char_cap applies during turn execution.
        app.thinking_level = "auto"
        await app.handle_user_input("explain AVX-VNNI vs AVX2 tradeoffs briefly")

    asyncio.run(run_turn())
    assert len(seen_calls) == 2
    assert any("KEY INSIGHT STEP 1" in str(m.get("content", "")) for m in seen_calls[1])
    assert "Finalized answer from draft." in buf.getvalue()


def test_kde_desktop_entry_shortcut_and_voice_hook(tmp_path: Path, monkeypatch) -> None:
    import io
    from rich.console import Console
    from local_ai.app import BaymaxTerminalApp
    from local_ai.cli import build_parser
    from local_ai.hardware import install_desktop_entry
    from local_ai.memory import BaymaxMemoryStore

    apps_dir = tmp_path / "apps"
    cfg_dir = tmp_path / "config"
    fake_bin = tmp_path / "baymax"
    fake_bin.write_text("#!/bin/sh\necho ok\n", encoding="utf-8")

    res = install_desktop_entry(
        shortcut="Meta+B",
        applications_dir=apps_dir,
        config_dir=cfg_dir,
        launcher_bin=fake_bin,
        terminal_bin="/usr/bin/konsole",
    )
    assert res["ok"] is True
    desktop_text = (apps_dir / "baymax.desktop").read_text(encoding="utf-8")
    assert f"Exec=/usr/bin/konsole -e {fake_bin} --resume" in desktop_text
    assert (cfg_dir / "kglobalshortcutsrc").is_file()
    assert "Meta+B" in (cfg_dir / "kglobalshortcutsrc").read_text(encoding="utf-8")

    ns = build_parser().parse_args(["desktop", "--shortcut", "Ctrl+Alt+B", "--json"])
    assert ns.command == "desktop" and ns.shortcut == "Ctrl+Alt+B" and ns.json is True
    ns_cp = build_parser().parse_args(["desktop", "--copilot", "--json"])
    assert ns_cp.command == "desktop" and ns_cp.copilot is True

    res_cp = install_desktop_entry(
        shortcut="copilot",
        applications_dir=apps_dir,
        config_dir=cfg_dir,
        launcher_bin=fake_bin,
        terminal_bin="/usr/bin/konsole",
    )
    assert res_cp["shortcut_keys"] == ["Meta+Shift+F23", "Meta+Shift+Touchpad Off"]
    assert "X-KDE-Shortcuts=Meta+Shift+F23,Meta+Shift+Touchpad Off" in (apps_dir / "baymax.desktop").read_text(encoding="utf-8")
    assert "Meta+Shift+F23" in (cfg_dir / "kglobalshortcutsrc").read_text(encoding="utf-8")

    buf = io.StringIO()
    app = BaymaxTerminalApp(
        base_url="http://127.0.0.1:19999",
        cwd=tmp_path,
        console=Console(file=buf, force_terminal=False, width=100),
        memory_store=BaymaxMemoryStore(tmp_path / ".baymax"),
    )
    monkeypatch.delenv("BAYMAX_STT_CMD", raising=False)
    monkeypatch.delenv("WHISPER_MODEL", raising=False)
    asyncio.run(app.handle_user_input("/voice"))
    assert "BAYMAX_STT_CMD" in buf.getvalue()

    seen_prompts: list[str] = []
    monkeypatch.setenv("BAYMAX_STT_CMD", "whisper-cli -m /tmp/demo.bin -f {wav}")
    monkeypatch.setattr("local_ai.app.check_voice_capabilities", lambda: {"recorder": "/usr/bin/pw-record", "stt_cmd": "mock", "ready": True})
    monkeypatch.setattr("local_ai.app.voice_record_and_transcribe", lambda secs: {"ok": True, "text": "check latest gemma models", "recorder": "/usr/bin/pw-record"})

    async def fake_turn() -> None:
        seen_prompts.append(str(app.messages[-1]["content"]))

    app._run_cancellable_turn = fake_turn  # type: ignore[method-assign]
    asyncio.run(app.handle_user_input("/voice 4"))
    assert seen_prompts == ["check latest gemma models"]


def test_speed_offload_core_tools_step_state_code_gate_and_feedback(tmp_path: Path) -> None:
    import io
    import json
    from rich.console import Console
    from local_ai.app import BaymaxTerminalApp, offload_older_turns_to_nvme
    from local_ai.baymax_head import load_gate_log_rows
    from local_ai.client import (
        StreamEvent,
        WorkflowStepTracker,
        assess_turn_confidence,
        has_sufficient_web_evidence,
    )
    from local_ai.engine import BAYMAX_PROFILE_TUNING, PROFILES
    from local_ai.evals import EvalCase, run_eval_case
    from local_ai.memory import BaymaxMemoryStore
    from local_ai.tools import TOOL_SCHEMAS, execute_tool, get_tool_schemas

    assert PROFILES["baymax"].prefix_disk is True
    assert BAYMAX_PROFILE_TUNING["baymax"]["ram_gb"] == 12.5

    # 1. Core toolbox is 16 compact schemas (<5.4KB) and `load_tools` expands groups cleanly.
    core = get_tool_schemas()
    assert len(core) == 16 and len(json.dumps(core)) < 5400
    assert len(get_tool_schemas(["git", "system"])) > len(core)
    lt_res = asyncio.run(execute_tool("load_tools", {"groups": ["git", "download"]}, tmp_path))
    assert lt_res.ok and "git_info" in lt_res.output and "hf_hub" in lt_res.output

    # 2. >3-turn NVMe offload archives older turns to kb.db while keeping last 3 verbatim.
    store = BaymaxMemoryStore(tmp_path / ".baymax")
    hist = []
    for i in range(1, 6):
        hist.append({"role": "user", "content": f"user turn {i}: secret_token_{i}"})
        hist.append({"role": "assistant", "content": f"assistant reply {i}"})
    trimmed, n_arch = offload_older_turns_to_nvme(hist, store, keep_user_turns=3)
    assert n_arch == 2
    assert "user turn 3" in str(trimmed) and "user turn 5" in str(trimmed)
    assert "NVMe archived 2 older turn" in str(trimmed[0]["content"])
    kb_hits = store.kb.search("secret_token_1", limit=3, source_kind="episodic")
    assert kb_hits

    # 3. WorkflowStepTracker + early web stop + code grounding confidence gate.
    trk = WorkflowStepTracker.from_plan_text("1. Read app\n2. Patch bug\n3. Run pytest")
    trk.advance(["read_file"], "checked lines")
    sp = trk.summary_prompt()
    assert "Step 1 OK" in sp and "Active Step 2/3: Patch bug" in sp

    assert has_sufficient_web_evidence(
        [
            ("web_search", True, '{"results":[{"url":"https://huggingface.co/google/gemma-4"},{"url":"https://ai.google.dev/gemma"},{"url":"https://blog.google/gemma-4"}]}'),
            ("fetch_url", True, '{"url":"https://huggingface.co/google/gemma-4"}'),
        ]
    )

    ws = tmp_path / "repo"
    (ws / "src").mkdir(parents=True)
    (ws / "src" / "ok.py").write_text("x = 1\n", encoding="utf-8")
    c_no_test = assess_turn_confidence("fix src/ok.py", "Done editing.", edited_files=["src/ok.py"], passed_check_cmd=None, workspace_root=ws)
    assert c_no_test.action == "verify_code"
    c_bad_path = assess_turn_confidence("explain", "See `src/nonexistent.py`.", tool_outputs=[("list_dir", True, "src/")], workspace_root=ws)
    assert c_bad_path.action == "verify_code"
    c_ok = assess_turn_confidence("fix src/ok.py", "Fixed `src/ok.py`.", tool_outputs=[("run_checks", True, '{"ok":true}')], edited_files=["src/ok.py"], passed_check_cmd="run_checks", workspace_root=ws)
    assert c_ok.action == "accept"

    # 4. /bad <what should have been done> overrides telemetry labels & saves corrective lesson.
    buf = io.StringIO()
    app = BaymaxTerminalApp(
        base_url="http://127.0.0.1:19999",
        cwd=ws,
        console=Console(file=buf, force_terminal=False, width=100),
        memory_store=store,
    )
    app.last_prompt_text = "latest gemma 4 release specs"
    app.last_gate_lane = "chat_direct"
    asyncio.run(app.handle_user_input("/bad should have searched web huggingface for gemma 4 specs"))
    assert "saved corrective lesson" in buf.getvalue()
    rows, mismatches = load_gate_log_rows(store.gate_logs_jsonl)
    assert mismatches >= 1
    assert any(p == "latest gemma 4 release specs" and lbl["route_lane"] == "web_live" and lbl["web_cat"] == "models" for p, lbl, _ in rows)
    assert any("What should have been done: should have searched web" in l.get("takeaway", "") for l in store.load_lessons())

    # 5. evals.py recovers cleanly with non-empty text if thinking burns the budget cleanly.
    class _EmptyThinkClient:
        async def fetch_status(self):
            from local_ai.client import ServerStatus
            return ServerStatus(online=True, state="ready", model_id="baymax v_1_35b", rss_gb=8.1, last_tok_s=22.0)

        async def eval_baymax_gate(self, *args, **kwargs):
            return None

        async def stream_chat(self, *, thinking_level, **kwargs):
            if thinking_level != "off":
                yield StreamEvent(kind="reasoning", text="long internal analysis...")
                yield StreamEvent(kind="usage", usage={"prompt_tokens": 100, "completion_tokens": 40})
            else:
                yield StreamEvent(kind="content", text="Grounded final answer.")
                yield StreamEvent(kind="usage", usage={"prompt_tokens": 120, "completion_tokens": 10})
            yield StreamEvent(kind="done", finish_reason="stop")

    out_eval = asyncio.run(
        run_eval_case(
            EvalCase(id="rec", suite="quick", description="recover", prompt="Explain limits.", thinking_level="low", max_steps=2, enable_tools=False),
            client=_EmptyThinkClient(),  # type: ignore[arg-type]
            model_id="baymax v_1_35b",
        )
    )
    assert out_eval.passed is True and "Grounded final answer." in out_eval.detail or out_eval.completion_tokens > 0


def test_web_html_skip_stack_honest_confidence_tight_cap_and_tool_delta(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import json
    from rich.console import Console
    from local_ai import internet
    from local_ai.client import StreamEvent, assess_turn_confidence
    from local_ai.engine import BAYMAX_MODEL_DISPLAY
    from local_ai.harness import LoadGovernor, SystemLoadSnapshot
    from local_ai.memory import BaymaxMemoryStore
    from local_ai.tools import _compact_json

    # 1. `_StructuredHTMLParser._skip_stack` handles hidden divs + icons without skipping the rest of the page.
    tricky_html = (
        "<html><head><title>Motobook 60 Specs</title></head><body>"
        "<div hidden>Hidden cookie modal <div class='inner'>still hidden</div></div>"
        "<p><i aria-hidden='true'></i>Ports: 2x USB-A 3.2 Gen 1, 2x USB-C 3.2 Gen 1, 1x HDMI 1.4b.</p>"
        "</body></html>"
    )
    page = internet.extract_structured_page(tricky_html, base_url="https://example.org/specs")
    assert "Hidden cookie modal" not in page["main_text"]
    assert "2x USB-A 3.2 Gen 1" in page["main_text"]
    assert "HDMI 1.4b" in page["main_text"]

    # 2. `_compact_json` prunes heavy secondary lists (`out_links`, `headings`) BEFORE crushing main `content`.
    big_fetch = {
        "url": "https://example.org/specs",
        "status": 200,
        "title": "Specs",
        "headings": [f"H{i} " + "x" * 80 for i in range(40)],
        "out_links": [{"text": f"Link {i}", "url": f"https://example.org/item/{i}"} for i in range(60)],
        "content": "SPEC_MARKER: 2x USB-A 3.2 Gen 1, 2x USB-C, 1x HDMI 1.4b. " + ("detail " * 80),
    }
    compacted = _compact_json(big_fetch, limit=1800)
    parsed_compact = json.loads(compacted)
    assert len(compacted) <= 1800
    assert "SPEC_MARKER" in parsed_compact["content"]
    assert len(parsed_compact["content"]) > 400

    # 3. Honest confidence audits: 403/blocked fetch rejected, bus-only chassis claims caught, truncation & entity mismatch caught.
    blocked_audit = assess_turn_confidence(
        "Motorola motobook 60 14IRH10R ports specs",
        "The Motorola motobook 60 14IRH10R appears to have USB ports.",
        tool_outputs=[
            ("web_search", True, json.dumps({"results": [{"url": "https://www.digit.in/motobook", "title": "Motorola motobook 60"}]})),
            ("fetch_url", True, json.dumps({"url": "https://www.lenovo.com/psref", "status": 403, "title": "Access Denied", "content": "Access Denied"})),
        ],
        web_used=2,
    )
    assert blocked_audit.score <= 0.72 and blocked_audit.action != "accept"

    chassis_audit = assess_turn_confidence(
        "how many usb-a and hdmi ports are on this laptop?",
        "Your laptop has 1 USB-A port and 1 HDMI 2.1 port.",
        tool_outputs=[("run_command", True, "00:14.0 USB controller: Intel Alder Lake xHCI")],
        web_used=0,
    )
    assert chassis_audit.action == "force_web_verify" and chassis_audit.score < 0.75

    trunc_audit = assess_turn_confidence("why did baymax do that?", "Let me explain why that happened because it checked the", web_used=0)
    assert trunc_audit.score <= 0.72

    dispute_audit = assess_turn_confidence("how the hell did you get that wrong?", "I made a mistake earlier and I am not completely sure.", web_used=0)
    assert dispute_audit.score <= 0.82

    offtopic_audit = assess_turn_confidence(
        "Motorola motobook 60 14IRH10R specs",
        "Here are some unrelated links.",
        tool_outputs=[("web_search", True, json.dumps({"results": [{"url": "https://example.org/banana", "title": "Banana recipes"}]}))],
        web_used=1,
    )
    assert offtopic_audit.action == "retry_search_query"

    # 4. `web_search(category="code")` falls back to general DDG Lite / Bing News when dev APIs return < 2 hits.
    async def empty_dev(*args, **kwargs):
        return []

    async def ddg_hit(client, query, limit):
        return [{"source": "web", "domain": "example.org", "title": "Motobook 60 14IRH10R Ports", "url": "https://example.org/moto", "snippet": "2 USB-A 2 USB-C HDMI 1.4b"}]

    monkeypatch.setattr(internet, "_search_hackernews", empty_dev)
    monkeypatch.setattr(internet, "_search_wikipedia_extracts", empty_dev)
    monkeypatch.setattr(internet, "_search_dev_apis", empty_dev)
    monkeypatch.setattr(internet, "_search_ddg_lite", ddg_hit)
    monkeypatch.setattr(internet, "_search_bing_news_rss", empty_dev)
    fallback_hits = asyncio.run(internet.web_search("Motorola motobook 60 14IRH10R ports specs", category="code", max_results=5))
    assert len(fallback_hits) == 1 and fallback_hits[0]["title"] == "Motobook 60 14IRH10R Ports"

    # 5. LoadGovernor tight budget gives 3400 max_tokens; BaymaxTerminalApp keeps soft_char_cap on xhigh->low clamp & accepts tool_delta.
    tight_snap = SystemLoadSnapshot(15.0, 2.2, 6.0, 2.2, 8, "tight")
    tight_budget = LoadGovernor().current_budget(tight_snap)
    assert tight_budget.default_max_tokens == 3400

    async def run_tight_and_tool_delta() -> None:
        buf = io.StringIO()
        app = BaymaxTerminalApp(
            base_url="http://127.0.0.1:19999",
            cwd=tmp_path,
            console=Console(file=buf, force_terminal=False, width=100),
            memory_store=BaymaxMemoryStore(tmp_path / ".baymax"),
        )
        app.status.online = True
        app.status.model_id = BAYMAX_MODEL_DISPLAY
        app.thinking_level = "xhigh"
        monkeypatch.setattr("local_ai.app.sample_system_load", lambda: tight_snap)

        observed_think_levels: list[str] = []
        observed_max_tokens: list[int | None] = []

        async def fake_gate(msgs, *, model=None, tools=None, dump_hidden=False, cache_slot=0):
            return {"head_loaded": False}

        async def fake_stream(*, model, messages, thinking_level, tools, temperature=None, max_tokens=None):
            observed_think_levels.append(thinking_level)
            observed_max_tokens.append(max_tokens)
            if len(observed_think_levels) == 1:
                yield StreamEvent(kind="tool_delta", text="web_search", usage={"chars": 42})
                # Exceed tight->low soft_char_cap (2400 chars) so Baymax terminates runaway thought cleanly.
                yield StreamEvent(kind="reasoning", text="x" * 2500)
                return
            yield StreamEvent(kind="content", text="Grounded concise answer.")
            yield StreamEvent(kind="usage", usage={"prompt_tokens": 50, "completion_tokens": 8})

        async def fake_poll():
            app.status.online = True
            return app.status

        app.client.fetch_status = fake_poll  # type: ignore[method-assign]
        app.client.eval_baymax_gate = fake_gate  # type: ignore[method-assign]
        app.client.stream_chat = fake_stream  # type: ignore[method-assign]

        await app.handle_user_input("Summarize this concept cleanly.")
        assert observed_think_levels[0] == "low"
        assert observed_max_tokens[0] == 3400
        assert observed_think_levels[-1] == "off"
        assert "Grounded concise answer." in app.last_answer

    asyncio.run(run_tight_and_tool_delta())


def test_live_tool_stream_file_writes_and_fast_code_thinking(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import json
    import sys
    from rich.console import Console
    from local_ai.client import BaymaxClient, StreamEvent, classify_turn_thinking
    from local_ai.engine import BAYMAX_MODEL_DISPLAY
    from local_ai.memory import BaymaxMemoryStore

    # 1. Server-side QwenToolStream emits live tool_stream deltas chunk-by-chunk without altering final parse.
    colibri_c_dir_p = Path(__file__).resolve().parents[1] / "colibri" / "c"
    if not (colibri_c_dir_p / "openai_server.py").is_file():
        return
    colibri_c_dir = str(colibri_c_dir_p)
    if colibri_c_dir not in sys.path:
        sys.path.insert(0, colibri_c_dir)
    import openai_server

    monkeypatch.setattr(openai_server, "CHAT_FLAVOR", "qwen36")
    tools = [
        {
            "type": "function",
            "function": {
                "name": "write_file",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                    "required": ["path", "content"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "run_command",
                "parameters": {
                    "type": "object",
                    "properties": {"command": {"type": "string"}},
                    "required": ["command"],
                },
            },
        },
    ]
    sample_reply = (
        "<tool_call>\n<function=write_file>\n"
        "<parameter=path>\nsrc/demo.py\n</parameter>\n"
        "<parameter=content>\ndef hi():\n    return 42\n</parameter>\n"
        "</function>\n</tool_call>\n"
        "<tool_call>\n<function=run_command>\n"
        "<parameter=command>\npytest -q\n</parameter>\n"
        "</function>\n</tool_call>"
    )
    events: list[dict[str, Any]] = []
    emitted_txt_with: list[str] = []
    emitted_txt_without: list[str] = []
    qts_live = openai_server.QwenToolStream(emitted_txt_with.append, tools, on_tool_stream=events.append)
    qts_base = openai_server.QwenToolStream(emitted_txt_without.append, tools)
    # Feed tiny 3-char chunks to stress split XML tags.
    for i in range(0, len(sample_reply), 3):
        frag = sample_reply[i : i + 3]
        qts_live.feed(frag)
        qts_base.feed(frag)
    calls_live = qts_live.finish()
    calls_base = qts_base.finish()
    assert "".join(emitted_txt_with) == "".join(emitted_txt_without)
    assert [c["function"] for c in calls_live] == [c["function"] for c in calls_base]
    assert len(calls_live) == 2

    wf_events = [e for e in events if e["index"] == 0]
    wf_body = "".join(e["chunk"] for e in wf_events if e["state"] == "writing" and e["arg_key"] == "content")
    assert wf_events[0]["state"] == "preparing"
    assert wf_events[1]["state"] == "start" and wf_events[1]["name"] == "write_file"
    assert any(e["state"] == "arg" and e["path"] == "src/demo.py" for e in wf_events)
    assert wf_body == "def hi():\n    return 42"
    assert "</parameter>" not in wf_body and "</function>" not in wf_body
    assert wf_events[-1]["state"] == "ready"

    rc_events = [e for e in events if e["index"] == 1]
    assert rc_events[0]["state"] == "preparing"
    assert rc_events[1]["state"] == "start" and rc_events[1]["name"] == "run_command"
    rc_cmd = "".join(e["chunk"] for e in rc_events if e["state"] == "writing" and e["arg_key"] == "command")
    assert rc_cmd == "pytest -q" and rc_events[-1]["state"] == "ready"

    # 2. JSON <tool_call> fallback emits start, writing, and ready cleanly.
    json_events: list[dict[str, Any]] = []
    qts_json = openai_server.QwenToolStream(lambda _s: None, tools, on_tool_stream=json_events.append)
    json_call = '<tool_call>{"name": "write_file", "arguments": {"path": "a.txt", "content": "hi"}}</tool_call>'
    for i in range(0, len(json_call), 4):
        qts_json.feed(json_call[i : i + 4])
    qts_json.finish()
    assert any(e["name"] == "write_file" and e["state"] == "start" for e in json_events)
    assert json_events[-1]["state"] == "ready"

    # 3. Simple code/file write prompt routes to crisp `low` (2000 char cap) instead of slow `medium` (5600).
    assert classify_turn_thinking([{"role": "user", "content": "create hello.py with a greeting"}]) == ("low", 2000)
    assert classify_turn_thinking([{"role": "user", "content": "debug race condition and optimize throughput"}])[0] == "high"
    assert classify_turn_thinking(
        [{"role": "user", "content": "fix bug"}, {"role": "tool", "content": "Traceback: exit_code: 1"}],
        step=1,
    ) == ("medium", 4200)

    # 4. Client sends X-Baymax-Tool-Stream: 1 and decodes delta.tool_stream -> StreamEvent(kind="tool_delta").
    captured_headers: dict[str, str] = {}

    class _FakeStreamResp:
        status_code = 200

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def aiter_lines(self):
            sse_items = [
                {"choices": [{"delta": {"tool_stream": {"index": 0, "name": "write_file", "path": "", "arg_key": "", "chunk": "", "chars": 0, "lines": 1, "state": "start"}}}]},
                {"choices": [{"delta": {"tool_stream": {"index": 0, "name": "write_file", "path": "demo.py", "arg_key": "content", "chunk": "print(1)\n", "chars": 9, "lines": 2, "state": "writing"}}}]},
                {"choices": [{"delta": {"tool_stream": {"index": 0, "name": "write_file", "path": "demo.py", "arg_key": "", "chunk": "", "chars": 9, "lines": 2, "state": "ready"}}}]},
            ]
            for item in sse_items:
                yield "data: " + json.dumps(item)
            yield "data: [DONE]"

    class _FakeAsyncClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        def stream(self, method, url, headers=None, json=None):
            captured_headers.update(headers or {})
            return _FakeStreamResp()

    monkeypatch.setattr("local_ai.client.httpx.AsyncClient", _FakeAsyncClient)

    async def run_client_check() -> None:
        cli = BaymaxClient("http://127.0.0.1:19999")
        got = [ev async for ev in cli.stream_chat(model=BAYMAX_MODEL_DISPLAY, messages=[{"role": "user", "content": "hi"}], thinking_level="off", tools=None)]
        assert captured_headers.get("X-Baymax-Tool-Stream") == "1"
        td = [ev for ev in got if ev.kind == "tool_delta"]
        assert len(td) == 3
        assert td[1].text == "write_file"
        assert td[1].timings and td[1].timings["path"] == "demo.py" and td[1].timings["chunk"] == "print(1)\n"

    asyncio.run(run_client_check())

    # 5. Terminal app streams write_file lines continuously & avoids duplicate body dump in confirmation panel.
    async def run_tui_stream_write() -> None:
        buf = io.StringIO()
        app = BaymaxTerminalApp(
            base_url="http://127.0.0.1:19999",
            cwd=tmp_path,
            console=Console(file=buf, force_terminal=False, width=100),
            memory_store=BaymaxMemoryStore(tmp_path / ".baymax"),
        )
        app.status.online = True
        app.status.model_id = BAYMAX_MODEL_DISPLAY
        app.policy.mode = app.policy.mode.__class__("yolo")
        step = 0

        async def fake_gate(msgs, *, model=None, tools=None, dump_hidden=False, cache_slot=0):
            return {"head_loaded": False}

        async def fake_stream(*, model, messages, thinking_level, tools, temperature=None, max_tokens=None):
            nonlocal step
            step += 1
            if step == 1:
                yield StreamEvent(kind="tool_delta", text="write_file", usage={"chars": 0, "lines": 1}, timings={"index": 0, "path": "", "arg_key": "", "chunk": "", "state": "start"})
                yield StreamEvent(kind="tool_delta", text="write_file", usage={"chars": 0, "lines": 1}, timings={"index": 0, "path": "demo.py", "arg_key": "path", "chunk": "", "state": "arg"})
                yield StreamEvent(kind="tool_delta", text="write_file", usage={"chars": 10, "lines": 2}, timings={"index": 0, "path": "demo.py", "arg_key": "content", "chunk": "def hi():\n", "state": "writing"})
                yield StreamEvent(kind="tool_delta", text="write_file", usage={"chars": 23, "lines": 2}, timings={"index": 0, "path": "demo.py", "arg_key": "content", "chunk": "    return 42", "state": "writing"})
                yield StreamEvent(kind="tool_delta", text="write_file", usage={"chars": 23, "lines": 2}, timings={"index": 0, "path": "demo.py", "arg_key": "", "chunk": "", "state": "ready"})
                yield StreamEvent(
                    kind="tool_calls",
                    tool_calls=[{
                        "id": "call_wf_1",
                        "type": "function",
                        "function": {"name": "write_file", "arguments": json.dumps({"path": "demo.py", "content": "def hi():\n    return 42"})},
                    }],
                )
            else:
                yield StreamEvent(kind="content", text="Created `demo.py`.")
                yield StreamEvent(kind="usage", usage={"prompt_tokens": 40, "completion_tokens": 6})

        async def fake_poll():
            app.status.online = True
            return app.status

        app.client.fetch_status = fake_poll  # type: ignore[method-assign]
        app.client.eval_baymax_gate = fake_gate  # type: ignore[method-assign]
        app.client.stream_chat = fake_stream  # type: ignore[method-assign]

        await app.handle_user_input("create demo.py")
        rendered = buf.getvalue()
        assert (tmp_path / "demo.py").read_text(encoding="utf-8") == "def hi():\n    return 42"
        assert "▸ writing write_file" in rendered
        assert "path: demo.py" in rendered
        assert "1 │ def hi():" in rendered
        assert "2 │     return 42" in rendered
        assert "└─ ready · 2 line(s) · 23 chars" in rendered
        # Streamed line should appear ONCE (not re-dumped inside the confirmation panel).
        assert rendered.count("def hi():") == 1
        assert "Saved" in rendered

    asyncio.run(run_tui_stream_write())


def test_smart_internet_harness_v2_and_prefix_diet(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import json
    from local_ai import internet
    from local_ai.client import assess_turn_confidence
    from local_ai.engine import BAYMAX_PROFILE_TUNING, build_engine_env, discover_topology, resolve_profile
    from local_ai.memory import BAYMAX_SYSTEM_PROMPT, BaymaxMemoryStore

    mem = BaymaxMemoryStore(tmp_path / ".baymax")
    kb = mem.kb

    # 1. HTML table extraction preserves cell boundaries cleanly.
    table_html = (
        "<html><head><title>Laptop Specs</title></head><body>"
        "<p>Intro paragraph about launch event.</p>"
        "<table><tr><th>Port</th><th>Count</th></tr>"
        "<tr><td>USB-A 3.2 Gen 1</td><td>2 ports</td></tr>"
        "<tr><td>HDMI 1.4b</td><td>1 port</td></tr></table>"
        "</body></html>"
    )
    page = internet.extract_structured_page(table_html, base_url="https://specs.example/moto")
    assert "USB-A 3.2 Gen 1" in page["main_text"] and "|" in page["main_text"] and "2 ports" in page["main_text"]

    # 2. BM25 extract_relevant_passages strips boilerplate/affiliate noise and extracts mid-article spec table.
    filler = "\n".join(
        [
            "When you purchase through links on our site, we may earn an affiliate commission.",
            "Subscribe to our newsletter for daily tech deals and cookie settings.",
        ]
        + [f"Generic review paragraph {i} talking about screen hinges and packaging box color." for i in range(45)]
    )
    deep_doc = (
        filler
        + "\nMotobook 60 14IRH10R Ports Table\nUSB-A 3.2 Gen 1 | 2 ports | one Always On\nUSB-C 3.2 Gen 1 | 2 ports | PD + DP 1.4\nHDMI 1.4b | 1 port\n"
        + filler[:1200]
    )
    focused = internet.extract_relevant_passages(deep_doc, "Motobook 60 14IRH10R USB-A HDMI ports", max_chars=900)
    assert "affiliate commission" not in focused.lower()
    assert "subscribe to our newsletter" not in focused.lower()
    assert "USB-A 3.2 Gen 1 | 2 ports" in focused and "HDMI 1.4b | 1 port" in focused
    assert len(focused) <= 900

    # 3. Opaque Google News redirect URL collapses to compact `ref:web:*`, stored in SQLite, and resolves cleanly.
    long_gnews = "https://news.google.com/rss/articles/" + ("CBMi9wJBVV95cUxO" * 22) + "?oc=5"
    short_ref = internet.shorten_redirect_url(long_gnews, title="News Hit", domain="news.google.com", kb=kb)
    assert short_ref.startswith("ref:web:") and len(short_ref) < 24
    assert kb.resolve_web_ref(short_ref) == long_gnews

    # 4. SQLite cache + 403/blocked fallback inside web_research + offline kb_search recall.
    fetch_calls: list[str] = []

    class _FakeResp:
        def __init__(self, url: str, status_code: int, text: str, ctype: str = "text/html"):
            self.url = url
            self.status_code = status_code
            self.text = text
            self.headers = {"content-type": ctype}

    class _FakeHttpClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def get(self, url: str, params=None):
            fetch_calls.append(url)
            if "blocked.example" in url:
                return _FakeResp(url, 403, "<html><title>Access Denied</title><body>403 Forbidden</body></html>")
            if "thin.example" in url:
                return _FakeResp(url, 200, "<html><body></body></html>")
            return _FakeResp(url, 200, table_html)

    async def fake_search_hits(q, *, max_results=8, category="auto", domains=None, kb=None):
        hits = [
            {"rank": 1, "source": "web", "domain": "blocked.example", "title": "Blocked Spec", "url": "https://blocked.example/spec", "snippet": "403"},
            {"rank": 2, "source": "news", "domain": "good1.example", "title": "Good One", "url": "https://good1.example/spec", "snippet": "2 USB-A"},
            {"rank": 3, "source": "docs", "domain": "thin.example", "title": "Thin", "url": "https://thin.example/spec", "snippet": ""},
            {"rank": 4, "source": "github", "domain": "good2.example", "title": "Good Two", "url": "https://good2.example/spec", "snippet": "HDMI 1.4b"},
        ]
        if kb is not None:
            kb.put_web_search_cache("test_key", hits)
        return hits[:max_results]

    monkeypatch.setattr(internet, "web_search", fake_search_hits)
    monkeypatch.setattr(internet.httpx, "AsyncClient", _FakeHttpClient)

    res1 = asyncio.run(execute_tool("web_research", {"query": "laptop USB-A HDMI ports", "max_sources": 2}, tmp_path, memory=mem))
    assert res1.ok
    b1 = json.loads(res1.output)
    assert b1["succeeded"] == 2 and b1["skipped_blocked"] >= 1
    assert {s["domain"] for s in b1["sources"]} == {"good1.example", "good2.example"}
    assert "blocked.example" not in res1.output

    # Second identical web_research call hits SQLite page cache with zero extra HTTP fetches.
    n_calls_after_first = len(fetch_calls)
    res2 = asyncio.run(execute_tool("web_research", {"query": "laptop USB-A HDMI ports", "max_sources": 2}, tmp_path, memory=mem))
    b2 = json.loads(res2.output)
    assert b2["succeeded"] == 2 and b2["cached_pages"] == 2
    assert len(fetch_calls) == n_calls_after_first

    # Cached pages are searchable offline via kb_search(source_kind="web").
    kb_hits = kb.search("USB-A HDMI ports", source_kind="web", limit=4)
    assert kb_hits and any("good1.example" in h["path"] or "good2.example" in h["path"] for h in kb_hits)
    assert kb.stats()["cached_pages"] >= 2

    # fetch_url accepts ref:web:* and resolves cleanly from kb.
    ref_res = asyncio.run(internet.fetch_url(short_ref, max_chars=800, kb=kb, use_cache=False))
    assert ref_res["status_code"] == 200 and "USB-A" in ref_res["content"]

    # assess_turn_confidence accepts ref:web:* URLs alongside https:// URLs.
    ref_audit = assess_turn_confidence(
        "latest laptop ports specs",
        "Verified 2x USB-A and 1x HDMI 1.4b.",
        tool_outputs=[
            ("web_search", True, json.dumps({"results": [{"url": short_ref, "domain": "tomshardware.com", "title": "laptop ports specs"}]})),
            ("web_research", True, res1.output),
        ],
        web_used=2,
    )
    assert ref_audit.score >= 0.90

    # 5. Prefix & RAM diet checks while strictly preserving 64K (65536) context window.
    assert len(BAYMAX_SYSTEM_PROMPT) < 2000
    assert BAYMAX_PROFILE_TUNING["baymax"]["ctx"] == 65536
    sysfs, proc, vk_hdr = _write_fake_hybrid_sysfs(tmp_path)
    topo = discover_topology(sysfs_root=sysfs, proc_root=proc, vulkan_header_path=vk_hdr)
    env = build_engine_env(resolve_profile("baymax"), topo, is_custom_native=True, base_env={})
    assert env["Q36_MAXT"] == "65536"
    assert env["COLI_PREFIX_STORE"] == "0"
    assert "COLI_PREFIX_STORE_MB" not in env
    # Verify COLI_PREFIX_STORE_MB=64 is still set when a profile keeps prefix_store=True with MTP off.
    no_mtp_tune = dict(BAYMAX_PROFILE_TUNING["lean"], prefix_store=True, mtp=False)
    monkeypatch.setitem(BAYMAX_PROFILE_TUNING, "lean", no_mtp_tune)
    lean_prof = resolve_profile("lean")
    lean_ps_prof = lean_prof.__class__(
        name=lean_prof.name,
        ctx=lean_prof.ctx,
        cap=lean_prof.cap,
        mtp_drafts=0,
        prefix_disk=lean_prof.prefix_disk,
        prefix_store=True,
        summary=lean_prof.summary,
    )
    env_no_mtp = build_engine_env(lean_ps_prof, topo, is_custom_native=True, base_env={})
    assert env_no_mtp["COLI_PREFIX_STORE"] == "1"
    assert env_no_mtp["COLI_PREFIX_STORE_MB"] == "64"


def test_engine_part_a_folder_briefing_smart_high_and_adaptive_temp(tmp_path: Path) -> None:
    from rich.console import Console
    from local_ai.app import _build_folder_briefing, _extract_prompt_directories
    from local_ai.client import (
        APP_THINKING_MODES,
        StreamEvent,
        resolve_adaptive_temperature,
        resolve_gate_thinking,
    )
    from local_ai.engine import (
        BAYMAX_MODEL_DISPLAY,
        build_engine_env,
        discover_topology,
        resolve_profile,
    )
    from local_ai.memory import BaymaxMemoryStore

    # 1. Engine profile defaults for Part A (baymax & balanced).
    sysfs, proc, vk_hdr = _write_fake_hybrid_sysfs(tmp_path)
    topo = discover_topology(sysfs_root=sysfs, proc_root=proc, vulkan_header_path=vk_hdr)
    bm_env = build_engine_env(resolve_profile("baymax"), topo, is_custom_native=True, base_env={})
    assert bm_env["Q36_MTP_DRAFTS"] == "3"
    assert "Q36_MTP_PMIN" not in bm_env
    assert bm_env["COLI_PREFIX_STORE"] == "0"
    assert "COLI_PREFIX_STORE_MB" not in bm_env
    assert bm_env["PILOT"] == "0"
    assert bm_env["Q36_MISS_DROP_W"] == "0.00"
    assert bm_env["Q36_MISS_MIN_KEEP"] == "4"
    assert bm_env["Q36_HYBRID_CORES"] == "2"
    assert bm_env["Q36_MTP_TOPK"] == "4"
    assert bm_env["Q36_MTP_WIN"] == "2048"
    assert bm_env["Q36_MAXT"] == "65536"
    assert bm_env["RAM_GB"] == "12.5"

    bal_env = build_engine_env(resolve_profile("balanced"), topo, is_custom_native=True, base_env={})
    assert bal_env["Q36_MTP_DRAFTS"] == "7"
    assert "Q36_MTP_PMIN" not in bal_env
    assert bal_env["COLI_PREFIX_STORE"] == "0"
    assert bal_env["Q36_MISS_DROP_W"] == "0.00"
    assert bal_env["PILOT"] == "2"

    # 2. Task-adaptive temperature.
    assert resolve_adaptive_temperature("fix the bug in src/app.py") == 0.15
    assert resolve_adaptive_temperature("casual brainstorming idea", step=1) == 0.15
    assert resolve_adaptive_temperature("read /tmp/some_folder") == 0.15
    assert resolve_adaptive_temperature("latest qwen models today?") == 0.2
    assert resolve_adaptive_temperature("tell me a funny bedtime story") == 0.6
    assert resolve_adaptive_temperature("tell me a funny bedtime story", explicit_temp=0.42) == 0.42

    # 3. `smart-high` effort scaling leaves explicit `xhigh` untouched.
    assert "smart-high" in APP_THINKING_MODES
    assert resolve_gate_thinking("smart-high", [{"role": "user", "content": "hello mate"}], step=0) == (
        "off",
        None,
        "smart-high->off",
    )
    assert resolve_gate_thinking(
        "smart-high",
        [{"role": "user", "content": "build a full-stack android app architecture from scratch"}],
        step=0,
    ) == ("xhigh", None, "smart-high->xhigh")
    assert resolve_gate_thinking(
        "smart-high",
        [{"role": "user", "content": "write a helper function for parsing csv"}],
        step=0,
    ) == ("high", 7200, "smart-high->high")
    assert resolve_gate_thinking(
        "smart-high",
        [
            {"role": "user", "content": "write a helper function"},
            {"role": "assistant", "content": ""},
            {"role": "tool", "content": "Saved demo.py"},
        ],
        step=1,
    ) == ("off", None, "smart-high-exec->off")
    assert resolve_gate_thinking(
        "smart-high",
        [
            {"role": "user", "content": "run tests"},
            {"role": "assistant", "content": ""},
            {"role": "tool", "content": "Traceback: exit_code: 1"},
        ],
        step=1,
    ) == ("high", 7200, "smart-high-recover->high")
    assert resolve_gate_thinking("xhigh", [{"role": "user", "content": "hello mate"}], step=0) == (
        "xhigh",
        None,
        "xhigh",
    )

    # 4. Path-aware folder briefing extraction + summary + empty dir.
    proj_dir = tmp_path / "sample_proj"
    (proj_dir / "src").mkdir(parents=True)
    (proj_dir / "pyproject.toml").write_text("[project]\nname = \"sample-proj\"\n", encoding="utf-8")
    (proj_dir / "src" / "main.py").write_text("def run_app():\n    return 'ok'\n", encoding="utf-8")
    empty_dir = tmp_path / "empty_proj"
    empty_dir.mkdir()

    home_s = str(Path.home())
    extracted = _extract_prompt_directories(f"ignore / and {home_s}, inspect {proj_dir}/ please", tmp_path)
    assert extracted == [proj_dir.resolve()]

    mem = BaymaxMemoryStore(tmp_path / ".baymax")
    # Unindexed directory must NOT trigger synchronous full-repo indexing inside _build_folder_briefing.
    unindexed_brief = _build_folder_briefing(proj_dir, mem.kb, query="run_app")
    assert "src/" in unindexed_brief and "pyproject.toml" in unindexed_brief
    assert mem.kb.stats()["documents"] == 0

    # Emoji-ending replies must NOT be penalized as truncated (conf 72% bug).
    from local_ai.client import assess_turn_confidence

    emoji_audit = assess_turn_confidence(
        "how are you?",
        "I'm doing great, ready to help you work on projects together? 💙",
        web_used=0,
    )
    assert emoji_audit.score >= 0.98

    mem.kb.index_file(proj_dir / "src" / "main.py")
    brief = _build_folder_briefing(proj_dir, mem.kb, query="run_app")
    assert "src/" in brief
    assert "pyproject.toml" in brief
    assert "sample-proj" in brief
    assert "main.py" in brief
    assert "run_app" in brief
    assert _build_folder_briefing(empty_dir, mem.kb) == "Directory is empty."

    # 5. End-to-end turn injects folder briefing once and passes adaptive temp 0.15.
    async def run_briefed_turn() -> None:
        buf = io.StringIO()
        app = BaymaxTerminalApp(
            base_url="http://127.0.0.1:19999",
            cwd=tmp_path,
            console=Console(file=buf, force_terminal=False, width=100),
            memory_store=mem,
            thinking="smart-high",
        )
        app.status.online = True
        app.status.model_id = BAYMAX_MODEL_DISPLAY
        seen_temps: list[float | None] = []
        seen_msgs: list[list[dict[str, Any]]] = []

        async def fake_poll():
            app.status.online = True
            return app.status

        async def fake_gate(msgs, *, model=None, tools=None, dump_hidden=False, cache_slot=0):
            return {"head_loaded": False}

        async def fake_stream(*, model, messages, thinking_level, tools, temperature=None, max_tokens=None):
            seen_temps.append(temperature)
            seen_msgs.append(list(messages))
            yield StreamEvent(kind="content", text="Briefing understood.")
            yield StreamEvent(kind="usage", usage={"prompt_tokens": 50, "completion_tokens": 5})

        app.client.fetch_status = fake_poll  # type: ignore[method-assign]
        app.client.eval_baymax_gate = fake_gate  # type: ignore[method-assign]
        app.client.stream_chat = fake_stream  # type: ignore[method-assign]

        await app.handle_user_input(f"read {proj_dir} and explain the layout")
        assert seen_temps and seen_temps[0] == 0.15
        joined_user = "\n".join(str(m.get("content") or "") for m in seen_msgs[0] if m.get("role") == "user")
        assert f"[Referenced folder briefing: {proj_dir.resolve()}]" in joined_user
        assert "pyproject.toml" in joined_user

    asyncio.run(run_briefed_turn())


def test_attached_engine_preexec_isolates_sigint_and_keeps_pgid(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import os
    import signal
    import subprocess
    import sys
    import time
    from local_ai import engine

    seen: dict[str, object] = {}
    (tmp_path / "models" / "qwen36-35b-heretic").mkdir(parents=True, exist_ok=True)
    cdir = tmp_path / "colibri" / "c"
    cdir.mkdir(parents=True, exist_ok=True)
    for fn in ("coli", "qwen36"):
        p = cdir / fn
        p.write_text("#!/bin/sh\n", encoding="utf-8")
        p.chmod(0o755)
    paths = engine.EnginePaths.discover(tmp_path)

    class _FakeProc:
        pid = 51515

        def poll(self):
            return None

    def _fake_popen(cmd, **kwargs):
        seen["start_new_session"] = kwargs.get("start_new_session")
        seen["preexec_fn"] = kwargs.get("preexec_fn")
        seen["env"] = kwargs.get("env")
        return _FakeProc()

    monkeypatch.setattr(engine, "probe_health", lambda *a, **kw: {"status": "ok"} if seen else None)
    monkeypatch.setattr(engine, "_stop_conflicting_kedo", lambda: [])
    real_popen = subprocess.Popen
    monkeypatch.setattr(engine.subprocess, "Popen", _fake_popen)

    res = engine.start_engine(paths=paths, attached=True, parent_pid=12345)
    assert res["status"] == "started"
    assert seen["start_new_session"] is False
    assert seen["env"]["Q36_PARENT_DEATH_SIG"] == "12345"
    preexec_fn = seen["preexec_fn"]
    assert callable(preexec_fn)

    # Real subprocess smoke test: child gets own PGID and survives SIGINT (killed only via SIGTERM).
    child = real_popen(
        [
            sys.executable,
            "-c",
            (
                "import os, signal, time; "
                "print(f'{os.getpgrp()}:{signal.getsignal(signal.SIGINT) == signal.SIG_IGN}', flush=True); "
                "time.sleep(10)"
            ),
        ],
        stdout=subprocess.PIPE,
        text=True,
        start_new_session=False,
        preexec_fn=preexec_fn,
    )
    try:
        assert child.stdout is not None
        line = child.stdout.readline().strip()
        pgid_s, ignored_s = line.split(":", 1)
        assert int(pgid_s) == child.pid
        assert int(pgid_s) != os.getpgrp()
        assert ignored_s == "True"
        os.kill(child.pid, signal.SIGINT)
        time.sleep(0.1)
        assert child.poll() is None
    finally:
        child.terminate()
        child.wait(timeout=3)

    # Verify coli preserves inherited SIG_IGN instead of resetting to default_int_handler.
    coli_path = Path(__file__).resolve().parents[1] / "colibri" / "c" / "coli"
    if not coli_path.is_file():
        return
    coli_src = coli_path.read_text(encoding="utf-8")
    assert "if signal.getsignal(signal.SIGINT) != signal.SIG_IGN:" in coli_src


def test_cancel_turn_preserves_engine_and_cleans_history(tmp_path: Path) -> None:
    import asyncio
    import io
    from rich.console import Console
    from local_ai.app import BaymaxTerminalApp
    from local_ai.memory import BaymaxMemoryStore

    mem = BaymaxMemoryStore(state_root=tmp_path / ".baymax")
    buf = io.StringIO()
    app = BaymaxTerminalApp(
        base_url="http://127.0.0.1:19999",
        cwd=tmp_path,
        console=Console(file=buf, force_terminal=False, width=100),
        memory_store=mem,
    )
    app.status.online = True
    app.messages = [
        {"role": "user", "content": "keep me"},
        {"role": "assistant", "content": "kept reply"},
    ]

    async def fake_poll():
        app.status.online = True
        return app.status

    async def fake_cancelled_turn() -> None:
        app.messages.append({"role": "assistant", "content": None, "tool_calls": [{"id": "c1"}]})
        raise asyncio.CancelledError()

    app.client.fetch_status = fake_poll  # type: ignore[method-assign]
    app.run_agent_turn = fake_cancelled_turn  # type: ignore[method-assign]

    asyncio.run(app.handle_user_input("abort this turn"))
    assert app.status.online is True
    assert app.messages == [
        {"role": "user", "content": "keep me"},
        {"role": "assistant", "content": "kept reply"},
    ]
    assert "stopped current prompt (engine still online" in buf.getvalue()

    # Fallback sanitizer also strips unresolved dangling tool_calls when pre_turn_msg_len is None.
    app.messages.append({"role": "assistant", "content": None, "tool_calls": [{"id": "orphan"}]})
    app._sanitize_cancelled_history(None)
    assert app.messages[-1]["content"] == "kept reply"


def test_prefix_warm_preempted_before_gate(tmp_path: Path) -> None:
    import asyncio
    import io
    from rich.console import Console
    from local_ai.app import BaymaxTerminalApp
    from local_ai.client import StreamEvent
    from local_ai.engine import BAYMAX_MODEL_DISPLAY
    from local_ai.memory import BaymaxMemoryStore

    async def scenario() -> None:
        mem = BaymaxMemoryStore(state_root=tmp_path / ".baymax")
        buf = io.StringIO()
        app = BaymaxTerminalApp(
            base_url="http://127.0.0.1:19999",
            cwd=tmp_path,
            console=Console(file=buf, force_terminal=False, width=100),
            memory_store=mem,
        )
        app.status.online = True
        app.status.model_id = BAYMAX_MODEL_DISPLAY

        events: list[str] = []
        warm_started = asyncio.Event()

        async def slow_warm() -> None:
            warm_started.set()
            try:
                await asyncio.sleep(30.0)
            except asyncio.CancelledError:
                events.append("warm_cancelled")
                raise

        async def fake_gate(msgs, *, model=None, tools=None, dump_hidden=False, cache_slot=0):
            events.append("gate_called")
            return {"head_loaded": False}

        async def fake_stream(*, model, messages, thinking_level, tools, temperature=None, max_tokens=None):
            yield StreamEvent(kind="content", text="Done.")
            yield StreamEvent(kind="usage", usage={"prompt_tokens": 10, "completion_tokens": 2})

        async def fake_poll():
            return app.status

        app.client.fetch_status = fake_poll  # type: ignore[method-assign]
        app.client.eval_baymax_gate = fake_gate  # type: ignore[method-assign]
        app.client.stream_chat = fake_stream  # type: ignore[method-assign]

        app._warm_task = asyncio.create_task(slow_warm())
        await warm_started.wait()
        await app.handle_user_input("hello now")
        assert events == ["warm_cancelled", "gate_called"]
        assert app._warm_task.done()

    asyncio.run(scenario())


def test_tool_progress_emitter_preparing_pulse_and_renderer() -> None:
    import importlib.util
    import io
    import sys
    from local_ai.app import _LiveToolStreamRenderer
    from local_ai.client import StreamEvent

    server_path = Path(__file__).resolve().parents[1] / "colibri" / "c" / "openai_server.py"
    if not server_path.is_file():
        pytest.skip("optional C engine server not bundled in public source repo")
    cdir = str(server_path.parent)
    if cdir not in sys.path:
        sys.path.insert(0, cdir)
    spec = importlib.util.spec_from_file_location("openai_server_pulse_test", server_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    emitted: list[dict[str, object]] = []
    em = mod._QwenToolProgressEmitter(emitted.append)
    em.feed("<tool_call>\n")
    assert emitted and emitted[0]["state"] == "preparing"
    assert emitted[0]["name"] == ""
    em.feed("<function=write_file>\n<parameter=path>\nhello.py\n</parameter>\n")
    em.feed("<parameter=content>\nprint(1)\n</parameter>\n</function>\n</tool_call>")
    em.finish()
    states = [e["state"] for e in emitted]
    assert states[0] == "preparing"
    assert "start" in states and "ready" in states
    assert em.announced_open is False

    # Renderer handles `preparing` without creating a bogus `"tool"` file header.
    class _FakeTTY(io.StringIO):
        def isatty(self) -> bool:
            return True

    tty_buf = _FakeTTY()
    r = _LiveToolStreamRenderer(tty_buf, is_tty=True, width=80, turn_t0=0.0)
    assert r.feed(
        StreamEvent(kind="tool_delta", text="tool", timings={"index": 0, "state": "preparing"}),
        now=1.0,
    ) is True
    assert "preparing tool call..." in tty_buf.getvalue()
    assert 0 not in r.calls
    assert r.feed(
        StreamEvent(kind="tool_delta", text="write_file", timings={"index": 0, "state": "start", "path": "hello.py"}),
        now=1.2,
    ) is True
    assert "writing `hello.py`" in tty_buf.getvalue()


def test_baymax_gate_route_uses_scheduler_admit() -> None:
    import contextlib
    import importlib.util
    import sys

    server_path = Path(__file__).resolve().parents[1] / "colibri" / "c" / "openai_server.py"
    if not server_path.is_file():
        pytest.skip("optional C engine server not bundled in public source repo")
    cdir = str(server_path.parent)
    if cdir not in sys.path:
        sys.path.insert(0, cdir)
    spec = importlib.util.spec_from_file_location("openai_server_gate_test", server_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    order: list[str] = []

    class _FakeScheduler:
        @contextlib.contextmanager
        def admit(self, cancelled, cache_slot):
            order.append(f"admit:{cache_slot}")
            yield 0.0, cache_slot

    class _FakeEngine:
        baymax_gate = True

        def decide_baymax_gate(self, prompt, *, dump_hidden=False, cache_slot=0, cancelled=None):
            order.append(f"decide:{cache_slot}")
            return {"head_loaded": False, "answers": {}}, {}

    class _FakeServer:
        kv_slots = 1
        model_id = "baymax"
        scheduler = _FakeScheduler()
        engine = _FakeEngine()

    sent: dict[str, object] = {}

    class _FakeHandler(mod.APIHandler):
        def __init__(self) -> None:
            self.server = _FakeServer()

        def client_disconnected(self):
            return False

        def send_json(self, code, payload, request_id):
            sent["code"] = code
            sent["payload"] = payload

    h = _FakeHandler()
    h.baymax_gate_route({"messages": [{"role": "user", "content": "hi"}], "cache_slot": 0}, "req_1")
    assert order == ["admit:0", "decide:0"]
    assert sent["code"] == 200


def test_append_only_turn_history_and_read_file_batch_caps(tmp_path: Path) -> None:
    import asyncio
    import io
    import json
    from rich.console import Console
    from local_ai.app import BaymaxTerminalApp
    from local_ai.client import StreamEvent
    from local_ai.engine import BAYMAX_MODEL_DISPLAY
    from local_ai.memory import BaymaxMemoryStore
    from local_ai.tools import DEFAULT_READ_CHARS, DEFAULT_READ_LINES, execute_tool

    # 1. Default read_file caps at 160 lines / 6,500 chars; explicit end_line still reads up to 300 lines.
    big_file = tmp_path / "big.c"
    big_file.write_text("\n".join(f"int line_{i} = {i};" for i in range(1, 351)) + "\n", encoding="utf-8")
    r_def = asyncio.run(execute_tool("read_file", {"path": str(big_file)}, tmp_path))
    assert r_def.ok
    assert f"{DEFAULT_READ_LINES}: int line_{DEFAULT_READ_LINES}" in r_def.output
    assert f"{DEFAULT_READ_LINES + 1}: int line_{DEFAULT_READ_LINES + 1}" not in r_def.output
    assert "pass start_line/end_line to read more" in r_def.output
    assert len(r_def.output) <= DEFAULT_READ_CHARS + 200

    wide_file = tmp_path / "wide.txt"
    wide_file.write_text("\n".join(f"{i}:" + ("x" * 100) for i in range(1, 120)) + "\n", encoding="utf-8")
    r_wide = asyncio.run(execute_tool("read_file", {"path": str(wide_file)}, tmp_path))
    assert r_wide.ok
    assert "truncated" in r_wide.output
    assert len(r_wide.output) <= DEFAULT_READ_CHARS + 200

    r_exp = asyncio.run(execute_tool("read_file", {"path": str(big_file), "start_line": 1, "end_line": 280}, tmp_path))
    assert r_exp.ok
    assert "280: int line_280 = 280;" in r_exp.output

    # 2. Parallel read-only batch trims combined output to keep single-step prefill bounded.
    # 3. Multi-step turn keeps earlier role="tool" messages 100% immutable (append-only prefix).
    files = []
    for idx in range(5):
        fp = tmp_path / f"mod_{idx}.py"
        fp.write_text("\n".join(f"val_{idx}_{ln} = '{'a' * 80}'" for ln in range(1, 80)) + "\n", encoding="utf-8")
        files.append(fp)

    async def scenario() -> None:
        mem = BaymaxMemoryStore(state_root=tmp_path / ".baymax")
        buf = io.StringIO()
        app = BaymaxTerminalApp(
            base_url="http://127.0.0.1:19999",
            cwd=tmp_path,
            console=Console(file=buf, force_terminal=False, width=100),
            memory_store=mem,
        )
        app.status.online = True
        app.status.model_id = BAYMAX_MODEL_DISPLAY
        app.plan_mode = "on"  # also exercise step_tracker branch (which used to prune mid-turn!)

        # Parallel batch cap test directly via _run_tool_batch.
        parallel_calls = [
            {
                "id": f"p{i}",
                "type": "function",
                "function": {"name": "read_file", "arguments": json.dumps({"path": str(files[i])})},
            }
            for i in range(4)
        ]
        await app._run_tool_batch(parallel_calls)
        total_batch_chars = sum(len(str(m.get("content") or "")) for m in app.messages if m.get("role") == "tool")
        assert total_batch_chars <= 14_000 + 4 * 120
        assert any("trimmed for fast prefill" in str(m.get("content") or "") for m in app.messages if m.get("role") == "tool")

        # Multi-step append-only invariant across 3 tool rounds (>= 5 tool calls total).
        app.messages.clear()
        seen_tool_snapshots: list[list[str]] = []
        call_no = 0

        async def fake_poll():
            return app.status

        async def fake_gate(msgs, *, model=None, tools=None, dump_hidden=False, cache_slot=0):
            return {"head_loaded": False}

        async def fake_stream(*, model, messages, thinking_level, tools, temperature=None, max_tokens=None):
            nonlocal call_no
            if tools is None:
                yield StreamEvent(kind="content", text="1. Read mod_0\n2. Read mod_1\n3. Read mod_2")
                yield StreamEvent(kind="usage", usage={"prompt_tokens": 20, "completion_tokens": 12})
                return
            seen_tool_snapshots.append([str(m.get("content") or "") for m in messages if m.get("role") == "tool"])
            if call_no < 3:
                start_i = call_no * 2
                tcs = [
                    {
                        "id": f"t_{start_i + k}",
                        "type": "function",
                        "function": {
                            "name": "read_file",
                            "arguments": json.dumps({"path": str(files[(start_i + k) % len(files)])}),
                        },
                    }
                    for k in range(2)
                ]
                call_no += 1
                yield StreamEvent(kind="tool_calls", tool_calls=tcs)
                yield StreamEvent(kind="usage", usage={"prompt_tokens": 100 + call_no * 200, "completion_tokens": 20})
            else:
                yield StreamEvent(kind="content", text="All modules read cleanly.")
                yield StreamEvent(kind="usage", usage={"prompt_tokens": 900, "completion_tokens": 10})

        app.client.fetch_status = fake_poll  # type: ignore[method-assign]
        app.client.eval_baymax_gate = fake_gate  # type: ignore[method-assign]
        app.client.stream_chat = fake_stream  # type: ignore[method-assign]

        await app.handle_user_input("read all modules step by step and summarize")
        assert len(seen_tool_snapshots) >= 4
        for prev, curr in zip(seen_tool_snapshots, seen_tool_snapshots[1:]):
            assert curr[: len(prev)] == prev
            assert all("[pruned " not in s for s in curr)

    asyncio.run(scenario())


def test_nvme_offload_only_triggers_near_64k_ceiling(tmp_path: Path) -> None:
    import asyncio
    import io
    from rich.console import Console
    from local_ai.app import BaymaxTerminalApp
    from local_ai.client import StreamEvent
    from local_ai.engine import BAYMAX_MODEL_DISPLAY
    from local_ai.memory import BaymaxMemoryStore

    async def scenario() -> None:
        mem = BaymaxMemoryStore(state_root=tmp_path / ".baymax")
        buf = io.StringIO()
        app = BaymaxTerminalApp(
            base_url="http://127.0.0.1:19999",
            cwd=tmp_path,
            console=Console(file=buf, force_terminal=False, width=100),
            memory_store=mem,
        )
        app.status.online = True
        app.status.model_id = BAYMAX_MODEL_DISPLAY

        async def fake_poll():
            return app.status

        async def fake_gate(msgs, *, model=None, tools=None, dump_hidden=False, cache_slot=0):
            return {"head_loaded": False}

        async def fake_stream(*, model, messages, thinking_level, tools, temperature=None, max_tokens=None):
            yield StreamEvent(kind="content", text="ok")
            yield StreamEvent(kind="usage", usage={"prompt_tokens": 500, "completion_tokens": 2})

        app.client.fetch_status = fake_poll  # type: ignore[method-assign]
        app.client.eval_baymax_gate = fake_gate  # type: ignore[method-assign]
        app.client.stream_chat = fake_stream  # type: ignore[method-assign]

        # Normal 6-turn conversation (<160K chars, last_prompt_tokens < 40K): zero NVMe offload.
        for i in range(1, 7):
            await app.handle_user_input(f"normal turn {i}")
        assert all("[NVMe archived " not in str(m.get("content") or "") for m in app.messages)
        assert sum(1 for m in app.messages if m.get("role") == "user") == 6
        assert mem.kb.search("normal turn 1", limit=3, source_kind="episodic") == []

        # Approaching 64K ceiling (last_prompt_tokens >= 44_000): archives oldest turns keeping last 4.
        app.last_prompt_tokens = 45_000
        await app.handle_user_input("turn 7 near ceiling")
        assert str(app.messages[0].get("content") or "").startswith("[NVMe archived ")
        assert "approaching 64K context" in buf.getvalue()
        assert mem.kb.search("normal turn 1", limit=3, source_kind="episodic")
        kept_users = [
            str(m.get("content") or "")
            for m in app.messages
            if m.get("role") == "user" and not str(m.get("content") or "").startswith("[NVMe archived ")
        ]
        assert kept_users == ["normal turn 4", "normal turn 5", "normal turn 6", "turn 7 near ceiling"]

    asyncio.run(scenario())


def test_frontier_intelligence_upgrades_1_to_4(tmp_path: Path) -> None:
    import asyncio
    import io
    import json
    from rich.console import Console
    from local_ai.app import SLASH_COMMANDS, BaymaxTerminalApp
    from local_ai.client import StreamEvent
    from local_ai.engine import BAYMAX_MODEL_DISPLAY
    from local_ai.intelligence import (
        extract_symbol_source,
        find_symbol_references,
        parse_critic_verdict,
        run_best_of_two,
        run_isolated_worker,
    )
    from local_ai.memory import BaymaxMemoryStore
    from local_ai.permissions import PermissionMode, ToolAccessPolicy
    from local_ai.tools import execute_tool, get_tool_schemas

    assert "/deep" in SLASH_COMMANDS and "/tdd" in SLASH_COMMANDS

    # ---- Upgrade #4: AST read_symbol & find_references (Python + C) ----
    py_file = tmp_path / "calc.py"
    py_file.write_text(
        "class MathBox:\n"
        "    def __init__(self, scale: int) -> None:\n"
        "        self.scale = scale\n\n"
        "    def compute(self, x: int) -> int:\n"
        "        return helper_mul(x, self.scale)\n\n"
        "def helper_mul(a: int, b: int) -> int:\n"
        "    return a * b\n",
        encoding="utf-8",
    )
    c_hdr = tmp_path / "ops.h"
    c_hdr.write_text("int fast_dot(int a, int b);\n", encoding="utf-8")
    c_src = tmp_path / "ops.c"
    c_src.write_text(
        '#include "ops.h"\n\n'
        "int fast_dot(int a, int b) {\n"
        "    if (a == 0) {\n"
        "        return 0;\n"
        "    }\n"
        "    return a * b;\n"
        "}\n\n"
        "int caller(void) {\n"
        "    return fast_dot(3, 4);\n"
        "}\n",
        encoding="utf-8",
    )

    py_sym = extract_symbol_source(py_file, "MathBox.compute")
    assert py_sym["found"] is True and "helper_mul" in py_sym["calls"]
    assert "def compute" in py_sym["source"] and "def helper_mul" not in py_sym["source"]

    py_miss = extract_symbol_source(py_file, "compu")
    assert py_miss["found"] is False and py_miss["suggestions"]

    c_sym = extract_symbol_source(c_src, "fast_dot")
    assert c_sym["found"] is True and c_sym["start_line"] == 3 and c_sym["end_line"] == 8
    assert "int fast_dot" in c_sym["source"] and "int caller" not in c_sym["source"]

    refs = find_symbol_references("fast_dot", tmp_path)
    assert refs["total_hits"] >= 3 and refs["files_matched"] == 2
    assert any(h["kind"] == "definition" for h in refs["hits"])
    assert any(h["kind"] == "reference" and h["file"] == "ops.c" for h in refs["hits"])

    # Tool wrappers + permission auto-allow in auto-read.
    pol_read = ToolAccessPolicy(cwd=tmp_path, mode=PermissionMode.AUTO_READ)
    pol_edit = ToolAccessPolicy(cwd=tmp_path, mode=PermissionMode.AUTO_EDIT)
    assert pol_read.check("read_symbol", {"path": str(py_file), "symbol": "helper_mul"}) == "allow"
    assert pol_read.check("find_references", {"symbol": "fast_dot"}) == "allow"
    assert pol_read.check("spawn_worker", {"task": "inspect", "mode": "read_only"}) == "allow"
    assert pol_read.check("spawn_worker", {"task": "edit", "mode": "edit"}) == "ask"
    assert pol_edit.check("spawn_worker", {"task": "edit", "mode": "edit"}) == "allow"

    rs_res = asyncio.run(execute_tool("read_symbol", {"path": str(py_file), "symbol": "helper_mul"}, tmp_path))
    assert rs_res.ok and "def helper_mul" in rs_res.output

    # ---- Upgrade #1: Isolated spawn_worker subagent (no recursion, clean summary) ----
    async def test_worker() -> None:
        seen_worker_tools: list[list[str]] = []
        step_i = 0

        class _WorkerClient:
            async def stream_chat(self, *, model, messages, thinking_level, tools, temperature=None, max_tokens=None):
                nonlocal step_i
                seen_worker_tools.append([t["function"]["name"] for t in (tools or [])])
                if step_i == 0:
                    step_i += 1
                    yield StreamEvent(
                        kind="tool_calls",
                        tool_calls=[
                            {
                                "id": "w1",
                                "type": "function",
                                "function": {"name": "read_symbol", "arguments": json.dumps({"path": str(py_file), "symbol": "helper_mul"})},
                            }
                        ],
                    )
                else:
                    yield StreamEvent(kind="content", text="helper_mul multiplies a and b at calc.py:8.")

        res = await run_isolated_worker(
            task="Explain helper_mul briefly",
            role="reader",
            mode="read_only",
            max_steps=3,
            cwd=tmp_path,
            client=_WorkerClient(),
            model=BAYMAX_MODEL_DISPLAY,
            inference_lock=asyncio.Lock(),
            policy=pol_read,
            tool_executor=lambda name, args: execute_tool(name, args, tmp_path),
            tool_schemas_fn=get_tool_schemas,
        )
        assert res["ok"] is True
        assert "read_symbol" in res["tools_used"]
        assert "helper_mul" in res["summary"]
        assert all("spawn_worker" not in names for names in seen_worker_tools)
        assert all("write_file" not in names for names in seen_worker_tools)

    asyncio.run(test_worker())

    # ---- Upgrade #2: Critic verdict parsing + /deep PASS/REVISE + Best-of-2 ----
    assert parse_critic_verdict("VERDICT: PASS")[0] is True
    p_rev, flaws = parse_critic_verdict("VERDICT: REVISE\n- Off-by-one bug in loop\n- Missing empty check")
    assert p_rev is False and len(flaws) == 2

    async def test_deep_and_tdd() -> None:
        mem = BaymaxMemoryStore(state_root=tmp_path / ".baymax")
        buf = io.StringIO()
        app = BaymaxTerminalApp(
            base_url="http://127.0.0.1:19999",
            cwd=tmp_path,
            console=Console(file=buf, force_terminal=False, width=100),
            memory_store=mem,
            mode=PermissionMode.YOLO,
        )
        app.status.online = True
        app.status.model_id = BAYMAX_MODEL_DISPLAY

        async def fake_poll():
            return app.status

        async def fake_gate(msgs, *, model=None, tools=None, dump_hidden=False, cache_slot=0):
            return {"head_loaded": False}

        app.client.fetch_status = fake_poll  # type: ignore[method-assign]
        app.client.eval_baymax_gate = fake_gate  # type: ignore[method-assign]

        # Best-of-2 judge picks B.
        bo2_calls = 0

        class _Bo2Client:
            async def stream_chat(self, *, model, messages, thinking_level, tools, temperature=None, max_tokens=None):
                nonlocal bo2_calls
                bo2_calls += 1
                if bo2_calls == 1:
                    yield StreamEvent(kind="content", text="Draft A basic")
                elif bo2_calls == 2:
                    yield StreamEvent(kind="content", text="Draft B handles edge cases")
                else:
                    yield StreamEvent(kind="content", text="WINNER: B\nDraft B handles edge cases cleanly.")

        bo2 = await run_best_of_two(
            user_prompt="design cache",
            client=_Bo2Client(),
            model=BAYMAX_MODEL_DISPLAY,
            inference_lock=asyncio.Lock(),
        )
        assert bo2["winner"] == "B" and "handles edge cases" in bo2["final"]

        # /deep REVISE triggers refinement; /deep PASS does not rewrite.
        stream_seq = 0

        async def deep_stream(*, model, messages, thinking_level, tools, temperature=None, max_tokens=None):
            nonlocal stream_seq
            sys_txt = str((messages[0] if messages else {}).get("content") or "")
            if "adversarial technical reviewer" in sys_txt:
                stream_seq += 1
                yield StreamEvent(
                    kind="content",
                    text="VERDICT: REVISE\n- Missing zero-division guard" if stream_seq == 1 else "VERDICT: PASS",
                )
                return
            if "Revise the draft answer" in sys_txt:
                yield StreamEvent(kind="content", text="Verified answer with zero-division guard.")
                return
            yield StreamEvent(kind="content", text="Initial draft answer.")
            yield StreamEvent(kind="usage", usage={"prompt_tokens": 20, "completion_tokens": 5})

        app.client.stream_chat = deep_stream  # type: ignore[method-assign]
        await app.handle_slash("/deep write safe_div function")
        assert "zero-division guard" in app.last_answer
        assert "deep critic caught 1 issue(s)" in buf.getvalue()

        # Verify-and-Repair TDD loop: edit -> failing run_checks -> auto repair -> passing run_checks -> finish.
        app.deep_mode = "off"
        app.messages.clear()
        tdd_phase = 0
        target_py = tmp_path / "mod.py"
        target_py.write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
        # Satisfy read-before-edit guard before simulated edits.
        await execute_tool("read_file", {"path": str(target_py)}, tmp_path, file_state=app.file_state)

        async def tdd_stream(*, model, messages, thinking_level, tools, temperature=None, max_tokens=None):
            nonlocal tdd_phase
            if tools is None:
                yield StreamEvent(kind="content", text="1. Edit mod.py\n2. Run check")
                yield StreamEvent(kind="usage", usage={"prompt_tokens": 20, "completion_tokens": 8})
                return
            tdd_phase += 1
            if tdd_phase == 1:
                yield StreamEvent(
                    kind="tool_calls",
                    tool_calls=[
                        {
                            "id": "e1",
                            "type": "function",
                            "function": {"name": "edit_file", "arguments": json.dumps({"path": str(target_py), "target": "a - b", "replacement": "a * b"})},
                        }
                    ],
                )
            elif tdd_phase == 2:
                yield StreamEvent(
                    kind="tool_calls",
                    tool_calls=[
                        {
                            "id": "c1",
                            "type": "function",
                            "function": {"name": "run_command", "arguments": json.dumps({"command": "python3 -c 'import mod; assert mod.add(2,3)==5'"})},
                        }
                    ],
                )
            elif tdd_phase == 3:
                # Model tries to stop despite failed check -> verify-and-repair loop must intercept!
                yield StreamEvent(kind="content", text="All done prematurely.")
            elif tdd_phase == 4:
                yield StreamEvent(
                    kind="tool_calls",
                    tool_calls=[
                        {
                            "id": "e2",
                            "type": "function",
                            "function": {"name": "edit_file", "arguments": json.dumps({"path": str(target_py), "target": "a * b", "replacement": "a + b"})},
                        }
                    ],
                )
            elif tdd_phase == 5:
                yield StreamEvent(
                    kind="tool_calls",
                    tool_calls=[
                        {
                            "id": "c2",
                            "type": "function",
                            "function": {"name": "run_command", "arguments": json.dumps({"command": "python3 -c 'import mod; assert mod.add(2,3)==5'"})},
                        }
                    ],
                )
            else:
                yield StreamEvent(kind="content", text="Fixed add() and verified assert passes.")
            yield StreamEvent(kind="usage", usage={"prompt_tokens": 50, "completion_tokens": 10})

        app.client.stream_chat = tdd_stream  # type: ignore[method-assign]
        await app.handle_slash("/tdd fix add() in mod.py")
        assert "verify-and-repair (1/2)" in buf.getvalue()
        assert "Fixed add() and verified assert passes." in app.last_answer
        assert "return a + b" in target_py.read_text(encoding="utf-8")

    asyncio.run(test_deep_and_tdd())


def test_q36_preload_enabled_for_pilot_zero_native_profile(tmp_path: Path) -> None:
    from local_ai.engine import build_engine_env, discover_topology, resolve_profile

    sysfs, proc, vk_hdr = _write_fake_hybrid_sysfs(tmp_path)
    topo = discover_topology(sysfs_root=sysfs, proc_root=proc, vulkan_header_path=vk_hdr)

    baymax_env = build_engine_env(resolve_profile("baymax"), topo, is_custom_native=True, base_env={})
    assert baymax_env["PILOT"] == "0"
    assert baymax_env["Q36_PRELOAD"] == "1"
    assert int(baymax_env["Q36_PRELOAD_THREADS"]) >= 2

    bal_env = build_engine_env(resolve_profile("balanced"), topo, is_custom_native=True, base_env={})
    assert int(bal_env["PILOT"]) >= 1
    assert "Q36_PRELOAD" not in bal_env

















