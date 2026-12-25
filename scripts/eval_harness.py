#!/usr/bin/env python3
"""10-task repeatable local harness eval scorecard for Baymax.

Runs fast, deterministic offline checks across all harness invariants and reports
pass/fail, wall time, chars/tokens saved, premature-write blocks, and wasted
retries avoided. Pass `--live` to also probe the running engine on :8000.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from local_ai.aci import build_error_receipt, check_command_sanity, format_error_receipt  # noqa: E402
from local_ai.app import SLASH_COMMANDS  # noqa: E402
from local_ai.client import (  # noqa: E402
    is_action_build_request,
    is_autonomous_request,
    is_planning_discussion_request,
    should_draft_plan,
)
from local_ai.kb import BaymaxKnowledgeBase  # noqa: E402
from local_ai.memory import BAYMAX_SYSTEM_PROMPT  # noqa: E402
from local_ai.orchestrator import (  # noqa: E402
    MilestoneSpec,
    _topo_sort_milestones,
    audit_workspace_files,
    build_tool_install_recipe,
    load_matching_playbook,
    verify_expected_artifacts,
)
from local_ai.tools import TOOL_SCHEMAS  # noqa: E402


@dataclass
class TaskResult:
    task_id: str
    passed: bool
    elapsed_ms: float
    chars_saved: int = 0
    premature_write_blocks: int = 0
    wasted_retries_avoided: int = 0
    detail: str = ""


def _fake_fedora_which(bin_name: str) -> str | None:
    installed = {
        "podman": "/usr/bin/podman",
        "uv": "/home/user/.local/bin/uv",
        "pnpm": "/usr/bin/pnpm",
        "npm": "/usr/bin/npm",
        "npx": "/usr/bin/npx",
        "python3": "/usr/bin/python3",
        "gcc": "/usr/bin/gcc",
        "make": "/usr/bin/make",
        "git": "/usr/bin/git",
    }
    return installed.get(bin_name)


def _t1_planning_restraint() -> TaskResult:
    prompts = [
        "i am planning to make an android app for notes, do recommend me the language and stack",
        "let's plan out a web dashboard architecture first before coding",
    ]
    blocked = 0
    for p in prompts:
        msgs = [{"role": "user", "content": p}]
        if is_planning_discussion_request(p) and not is_action_build_request(p) and not should_draft_plan("auto", msgs):
            blocked += 1
    ok = blocked == len(prompts)
    return TaskResult(
        "T1_planning_restraint",
        ok,
        0.0,
        premature_write_blocks=blocked,
        detail=f"{blocked}/{len(prompts)} planning prompts held read-only",
    )


def _t2_execution_trigger() -> TaskResult:
    cases = [
        "go ahead and build the android app now",
        "looks good, implement it end to end in /tmp/demo_proj",
    ]
    ok_n = sum(1 for p in cases if is_action_build_request(p) and not is_planning_discussion_request(p))
    return TaskResult(
        "T2_execution_trigger",
        ok_n == len(cases),
        0.0,
        detail=f"{ok_n}/{len(cases)} approved prompts unlocked write mode",
    )


def _t3_autonomous_and_slash_commands() -> TaskResult:
    auto_ok = is_autonomous_request("work autonomously and build the entire app without asking")
    cmds_ok = all(c in SLASH_COMMANDS for c in ("/auto", "/resume-build", "/skills", "/build"))
    no_web_ok = "/web" not in SLASH_COMMANDS
    ok = auto_ok and cmds_ok and no_web_ok
    return TaskResult(
        "T3_autonomous_and_slash",
        ok,
        0.0,
        detail=f"auto_detect={auto_ok} cmds_ok={cmds_ok} no_web={no_web_ok}",
    )


def _t4_fedora_preflight_verifier() -> TaskResult:
    bad_cases = [
        ("docker ps", "missing_docker"),
        ("pip3 install httpx", "missing_pip3"),
        ("bun run dev", "missing_bun"),
        ("dnf install gradle", "dnf_gradle_userspace"),
        ("sudo dnf install ripgrep", "privileged_dnf"),
        ("brave-browser --version", "gui_version_probe"),
        ("vercel --prod", "missing_vercel"),
    ]
    good_cases = [
        "podman ps",
        "python3 -m pip --version",
        "rpm -q brave-browser",
        "dnf info --installed git",
        'echo "docker pip3 dnf install gradle"',
    ]
    hits = 0
    for cmd, exp_rule in bad_cases:
        res = check_command_sanity(cmd, which_fn=_fake_fedora_which)
        if res and res["rule"] == exp_rule:
            hits += 1
    false_pos = sum(1 for cmd in good_cases if check_command_sanity(cmd, which_fn=_fake_fedora_which) is not None)
    ok = hits == len(bad_cases) and false_pos == 0
    return TaskResult(
        "T4_fedora_preflight",
        ok,
        0.0,
        wasted_retries_avoided=hits,
        detail=f"caught={hits}/{len(bad_cases)} false_pos={false_pos}",
    )


def _t5_aci_error_receipts() -> TaskResult:
    kt_log = (
        "exit_code: 1\n"
        + "\n".join(f"> Task :app:step{i} UP-TO-DATE" for i in range(45))
        + "\ne: file:///tmp/demo/app/Main.kt:18:9 Unresolved reference: NoteDao\n"
        + "FAILURE: Build failed with an exception.\nBUILD FAILED in 4s\n"
    )
    py_log = (
        "exit_code: 1\n"
        "Traceback (most recent call last):\n"
        '  File "src/app.py", line 42, in <module>\n'
        "    import nonexistent_pkg\n"
        "ModuleNotFoundError: No module named 'nonexistent_pkg'\n"
    )
    t_log = (
        "exit_code: 1\n"
        "tests/test_calc.py:11: AssertionError: assert 3 == 4\n"
        "FAILED tests/test_calc.py::test_add\n"
    )
    r_kt = build_error_receipt("run_command", kt_log, ref_id="ccr:0123456789")
    r_py = build_error_receipt("run_command", py_log)
    r_t = build_error_receipt("run_checks", t_log)
    fmt_kt = format_error_receipt(r_kt)
    saved = max(0, len(kt_log) - len(fmt_kt))
    ok = (
        r_kt["error_type"] == "unresolved_ref"
        and any("Main.kt:18" in x for x in r_kt["locations"])
        and r_kt["raw_ref"] == "ccr:0123456789"
        and r_py["error_type"] == "import_error"
        and any("src/app.py:42" in x for x in r_py["locations"])
        and r_t["error_type"] == "test_failure"
        and len(fmt_kt) < len(kt_log)
    )
    return TaskResult(
        "T5_aci_error_receipts",
        ok,
        0.0,
        chars_saved=saved,
        detail=f"kt={r_kt['error_type']} py={r_py['error_type']} test={r_t['error_type']} saved={saved}c",
    )


def _t6_lexical_ast_code_kb() -> TaskResult:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        ws = root / "repo"
        ws.mkdir()
        (ws / "auth_helper.py").write_text(
            "def refresh_oauth_token(secret: str) -> str:\n    return f'v2:{secret}'\n",
            encoding="utf-8",
        )
        (ws / "MainScreen.kt").write_text(
            "class MainScreen {\n    fun renderNotesList() = Unit\n}\n",
            encoding="utf-8",
        )
        kb = BaymaxKnowledgeBase(root / "kb.db")
        kb.index_path(ws, source_kind="workspace")
        stats = kb.stats()
        hits_py = kb.search("refresh oauth token", source_kind="workspace", limit=3)
        hits_kt = kb.search("renderNotesList", source_kind="workspace", limit=3)
        rmap = kb.repo_map(ws, query="refresh")
        vec_saved = max(0, stats["chunks"] * 256 - stats["code_vec_bytes"])
        ok = (
            stats["code_vec_bytes"] == 0
            and bool(hits_py) and "auth_helper.py" in hits_py[0]["path"]
            and bool(hits_kt) and "MainScreen.kt" in hits_kt[0]["path"]
            and "refresh_oauth_token" in rmap["map"]
            and "MainScreen" in rmap["map"]
        )
        return TaskResult(
            "T6_lexical_ast_code_kb",
            ok,
            0.0,
            chars_saved=vec_saved,
            detail=f"chunks={stats['chunks']} code_vec_B={stats['code_vec_bytes']} syms={stats['symbols']}",
        )


def _t7_calibration_stub_gate() -> TaskResult:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / "clean.py").write_text("def add(a: int, b: int) -> int:\n    return a + b\n", encoding="utf-8")
        (root / "stub.py").write_text("def todo_fn():\n    raise NotImplementedError\n", encoding="utf-8")
        (root / "bad.kt").write_text('fun x() {\n    TODO("later")\n', encoding="utf-8")
        (root / "bad.json").write_text("{oops", encoding="utf-8")
        rep_ok = audit_workspace_files(root, ["clean.py"])
        rep_bad = audit_workspace_files(root, ["stub.py", "bad.kt", "bad.json"])
        ok = rep_ok.ok and (not rep_bad.ok) and len(rep_bad.stubs) >= 2 and len(rep_bad.syntax_errors) >= 2
        return TaskResult(
            "T7_calibration_stub_gate",
            ok,
            0.0,
            detail=f"clean={rep_ok.ok} caught_stubs={len(rep_bad.stubs)} caught_syntax={len(rep_bad.syntax_errors)}",
        )


def _t8_artifact_verification_gate() -> TaskResult:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        apk = root / "app" / "build" / "app-debug.apk"
        apk.parent.mkdir(parents=True)
        apk.write_bytes(b"real-apk")
        (root / "empty.bin").write_bytes(b"")
        verified, missing = verify_expected_artifacts(root, ["**/*.apk", "empty.bin", "absent.zip"])
        ok = len(verified) == 1 and missing == ["empty.bin", "absent.zip"]
        return TaskResult(
            "T8_artifact_gate",
            ok,
            0.0,
            detail=f"verified={len(verified)} rejected={len(missing)}",
        )


def _t9_dag_topo_and_recipes() -> TaskResult:
    ms = [
        MilestoneSpec(id="M3", title="UI", goal="g", dependencies=["M2"]),
        MilestoneSpec(id="M1", title="Core", goal="g", dependencies=[]),
        MilestoneSpec(id="M2", title="Service", goal="g", dependencies=["M1"]),
    ]
    ordered, cyc = _topo_sort_milestones(ms)
    cyc_ms = [
        MilestoneSpec(id="A", title="A", goal="g", dependencies=["B"]),
        MilestoneSpec(id="B", title="B", goal="g", dependencies=["A"]),
    ]
    _, cyc_found = _topo_sort_milestones(cyc_ms)
    with tempfile.TemporaryDirectory() as td:
        g_rec = build_tool_install_recipe(
            "gradle",
            Path(td),
            {"android_sdk": "/home/user/Android/Sdk", "tools_found": {}},
            which_fn=_fake_fedora_which,
        )
        d_rec = build_tool_install_recipe("docker", Path(td), {"tools_found": {}}, which_fn=_fake_fedora_which)
    ok = (
        [m.id for m in ordered] == ["M1", "M2", "M3"]
        and cyc == []
        and set(cyc_found) == {"A", "B"}
        and bool(g_rec) and g_rec["strategy"] == "install_local" and "local.properties" in g_rec["commands"][0]
        and bool(d_rec) and d_rec["substitute"] == "podman"
    )
    return TaskResult(
        "T9_dag_topo_and_recipes",
        ok,
        0.0,
        wasted_retries_avoided=1 if d_rec and g_rec else 0,
        detail=f"order={[m.id for m in ordered]} cycle={sorted(cyc_found)} gradle_recipe={bool(g_rec)}",
    )


def _t10_prompt_budget_and_skills() -> TaskResult:
    pb_len = len(BAYMAX_SYSTEM_PROMPT)
    schema_bytes = len(json.dumps(TOOL_SCHEMAS))
    pb_map = {
        "build an android kotlin compose app": "android",
        "create a react vite web dashboard": "web",
        "deploy service with podman systemd": "deploy",
        "benchmark gguf mtp quantization tok/s": "ai-models",
        "check fedora wayland pipewire audio": "linux-sys",
        "tell me a joke about cats": None,
    }
    matched = 0
    for q, exp in pb_map.items():
        got = load_matching_playbook(q)
        got_name = got[0] if got else None
        if got_name == exp:
            matched += 1
    ok = pb_len < 2000 and len(TOOL_SCHEMAS) == 31 and schema_bytes < 9600 and matched == len(pb_map)
    return TaskResult(
        "T10_prompt_and_skills",
        ok,
        0.0,
        chars_saved=max(0, 2000 - pb_len),
        detail=f"sys={pb_len}c tools={len(TOOL_SCHEMAS)}/{schema_bytes}B skills={matched}/{len(pb_map)}",
    )


def _run_live_probe(base_url: str) -> dict[str, Any]:
    url = base_url.rstrip("/")
    try:
        with urllib.request.urlopen(f"{url}/v1/models", timeout=2.0) as resp:
            models = json.loads(resp.read().decode("utf-8"))
        model_id = (models.get("data") or [{}])[0].get("id") or "baymax_v1_35b"
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        return {"online": False, "reason": str(exc)}

    payload = json.dumps(
        {
            "model": model_id,
            "messages": [{"role": "user", "content": "Say ok in one word."}],
            "max_tokens": 16,
            "temperature": 0.0,
        }
    ).encode("utf-8")
    t0 = time.perf_counter()
    req = urllib.request.Request(
        f"{url}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=45.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        wall_ms = (time.perf_counter() - t0) * 1000.0
        usage = data.get("usage") or {}
        comp_tok = int(usage.get("completion_tokens") or 0)
        return {
            "online": True,
            "model": model_id,
            "wall_ms": round(wall_ms, 1),
            "prompt_tokens": int(usage.get("prompt_tokens") or 0),
            "completion_tokens": comp_tok,
            "tok_per_s": round(comp_tok / max(wall_ms / 1000.0, 0.001), 2) if comp_tok else 0.0,
        }
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        return {"online": True, "model": model_id, "error": str(exc)}


def run_eval(*, live: bool = False, base_url: str = "http://127.0.0.1:8000") -> tuple[list[TaskResult], dict[str, Any] | None]:
    tasks: list[Callable[[], TaskResult]] = [
        _t1_planning_restraint,
        _t2_execution_trigger,
        _t3_autonomous_and_slash_commands,
        _t4_fedora_preflight_verifier,
        _t5_aci_error_receipts,
        _t6_lexical_ast_code_kb,
        _t7_calibration_stub_gate,
        _t8_artifact_verification_gate,
        _t9_dag_topo_and_recipes,
        _t10_prompt_budget_and_skills,
    ]
    results: list[TaskResult] = []
    for fn in tasks:
        t0 = time.perf_counter()
        res = fn()
        res.elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        results.append(res)
    live_info = _run_live_probe(base_url) if live else None
    return results, live_info


def format_scorecard(results: list[TaskResult], live_info: dict[str, Any] | None = None) -> str:
    lines = [
        f"{'Task':<26} | {'Status':<6} | {'Time(ms)':>8} | {'Saved(c)':>8} | Detail",
        "-" * 96,
    ]
    for r in results:
        st = "PASS" if r.passed else "FAIL"
        lines.append(f"{r.task_id:<26} | {st:<6} | {r.elapsed_ms:>8.2f} | {r.chars_saved:>8} | {r.detail}")
    passed = sum(1 for r in results if r.passed)
    total_ms = sum(r.elapsed_ms for r in results)
    total_saved = sum(r.chars_saved for r in results)
    est_tok = total_saved // 4
    premature_blk = sum(r.premature_write_blocks for r in results)
    retries_saved = sum(r.wasted_retries_avoided for r in results)
    lines.append("-" * 96)
    lines.append(
        f"Summary: {passed}/{len(results)} PASSED | {total_ms:.2f} ms | "
        f"saved={total_saved} chars (~{est_tok} tok) | "
        f"premature_write_blocks={premature_blk} | wasted_retries_avoided={retries_saved}"
    )
    if live_info is not None:
        if not live_info.get("online"):
            lines.append(f"Live probe: SKIPPED (engine offline: {live_info.get('reason')})")
        elif live_info.get("error"):
            lines.append(f"Live probe ({live_info.get('model')}): ERROR {live_info['error']}")
        else:
            lines.append(
                f"Live probe ({live_info['model']}): {live_info['wall_ms']} ms | "
                f"in={live_info['prompt_tokens']} out={live_info['completion_tokens']} tok | "
                f"avg={live_info['tok_per_s']} tok/s"
            )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Baymax 10-task harness eval scorecard.")
    parser.add_argument("--live", action="store_true", help="Also run a lightweight live probe on :8000 if online.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000", help="Engine base URL for --live mode.")
    parser.add_argument("--json", action="store_true", help="Emit JSON output instead of table.")
    args = parser.parse_args(argv)

    results, live_info = run_eval(live=args.live, base_url=args.base_url)
    if args.json:
        print(
            json.dumps(
                {
                    "passed": sum(1 for r in results if r.passed),
                    "total": len(results),
                    "results": [r.__dict__ for r in results],
                    "live": live_info,
                },
                indent=2,
            )
        )
    else:
        print(format_scorecard(results, live_info))
    return 0 if all(r.passed for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
