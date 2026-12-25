"""Regression tests covering Batch 1, Batch 2, and Batch 3 bug fixes."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from local_ai.app import BaymaxTerminalApp
from local_ai.cli import build_parser
from local_ai.client import build_chat_payload, resolve_adaptive_temperature
from local_ai.discipline import GateSpec, load_gates, parse_goldfish_verdict, verify_gates
from local_ai.grounding import (
    _DISPATCH_CMD_RE,
    _SYSTEMCTL_CHANGE_RE,
    audit_claims,
    compute_token_entropy_summary,
)
from local_ai.headroom import compress_tool_output
from local_ai.intelligence import extract_symbol_source
from local_ai.internet import _BLOCKED_BODY_RE, _domain_of, fetch_with_obscura
from local_ai.kb import BaymaxKnowledgeBase
from local_ai.memory import BaymaxMemoryStore
from local_ai.orchestrator import MilestoneSpec, ProjectPlan
from local_ai.permissions import PermissionMode, ToolAccessPolicy
from local_ai.tools import (
    TOOL_SCHEMAS,
    _check_brace_balance,
    _exec_edit_file,
    _exec_edit_symbol,
    _exec_fetch_url,
    _exec_git_info,
    _exec_run_command,
    _exec_write_file,
    execute_tool,
)
from local_ai.workspaces import list_projects


def test_b1_permissions_and_git_diff_ref(tmp_path: Path) -> None:
    pol = ToolAccessPolicy(cwd=tmp_path, mode=PermissionMode.AUTO_READ)
    msg = pol.allow_always("run_command", {"command": "   "})
    assert "ignored" in msg and "" not in pol.allowed_cmd_prefixes
    pol.allow_always("run_command", {"command": "ls -la"})
    assert pol.check("run_command", {"command": "ls foo"}) == "allow"
    for bad in ("ls\nid", "ls\rid", "ls & id", "ls && id", "ls | cat"):
        assert pol.check("run_command", {"command": bad}) == "ask"
    pol.allow_always("git_info", {"action": "status", "path": str(tmp_path)})
    assert pol.check("git_info", {"action": "status", "path": str(tmp_path)}) == "allow"
    assert pol.check("git_info", {"action": "checkpoint", "path": str(tmp_path)}) == "ask"
    pol.allow_always("git_info", {"action": "diff", "path": str(tmp_path)})
    assert pol.check("git_info", {"action": "diff", "ref": "--output=/tmp/nope", "path": str(tmp_path)}) == "ask"

    pol.allow_always("http_api", {"method": "GET"})
    assert pol.check("http_api", {"method": "GET"}) == "allow"
    assert pol.check("http_api", {"method": "DELETE"}) == "ask"

    subprocess.run(["git", "init", "-q"], cwd=str(tmp_path), check=True)
    out_file = tmp_path / "should_not_exist"
    res = _exec_git_info({"action": "diff", "ref": f"--output={out_file}"}, tmp_path)
    assert not res.ok and not out_file.exists()


def test_b1_kb_ccr_collision_cap_and_query(tmp_path: Path) -> None:
    kb = BaymaxKnowledgeBase(tmp_path / "kb.db")
    with pytest.raises(ValueError):
        kb.put_ccr_blob("", "t", "x", "h")
    with pytest.raises(ValueError):
        kb.put_ccr_blob("ccr:empty", "t", "", "h")

    h1 = hashlib.sha256(b"alpha").hexdigest()
    h2 = hashlib.sha256(b"beta").hexdigest()
    r1 = kb.put_ccr_blob("ccr:0123456789", "t", "alpha", h1)
    r2 = kb.put_ccr_blob("ccr:0123456789", "t", "beta", h2)
    assert r1 != r2 and len(r2) > len(r1)

    # Inverted/zero line ranges + empty blob + match count excluding sentinel
    lines = "\n".join(f"match line {i}" for i in range(60))
    rm = kb.put_ccr_blob("ccr:lines", "t", lines, hashlib.sha256(lines.encode()).hexdigest())
    q_res = kb.query_ccr_blob(rm, query="match", max_chars=120)
    assert q_res["ok"] and "... [truncated]" in q_res["content"]
    assert q_res["matches"] == len([ln for ln in q_res["content"].splitlines() if ln != "... [truncated]"])
    inv = kb.query_ccr_blob(rm, start_line=5, end_line=2)
    assert inv["ok"] and inv["start_line"] == 2 and inv["end_line"] == 5

    # Byte cap enforcement (32 MiB)
    big = "Z" * (12 * 1024 * 1024)
    for rid in ("ccr:b1", "ccr:b2", "ccr:b3"):
        kb.put_ccr_blob(rid, "t", big, hashlib.sha256((rid + big[:16]).encode()).hexdigest())
    with kb._connect() as conn:
        tot = conn.execute("SELECT COALESCE(SUM(orig_chars), 0) FROM ccr_blobs").fetchone()[0]
    assert tot <= 32 * 1024 * 1024


def test_b1_discipline_gates_validation_and_timeout(tmp_path: Path) -> None:
    gp = tmp_path / ".baymax-gates.json"
    gp.write_text(
        json.dumps(
            {
                "gates": [
                    {"id": "ok_g", "cmd": "echo stdout_ok && echo stderr_bad >&2", "expect_exit": 0, "expect_regex": "stdout_ok"},
                    {"id": "err_only", "cmd": "echo stderr_only >&2", "expect_exit": 0, "expect_regex": "stderr_only"},
                    {"id": "bad_bool", "cmd": "true", "expect_exit": True},
                    {"id": "bad_float", "cmd": "true", "expect_exit": 1.5},
                    {"id": "bad_str", "cmd": "true", "expect_exit": "nope"},
                ]
            }
        )
    )
    loaded = load_gates(tmp_path)
    assert [g.id for g in loaded] == ["ok_g", "err_only"]
    rep = verify_gates(tmp_path, loaded, sandbox_mode="off")
    rmap = {r.id: r for r in rep.results}
    assert rmap["ok_g"].passed
    assert not rmap["err_only"].passed

    rep_to = verify_gates(
        tmp_path,
        [GateSpec(id="to", cmd="sh -c 'sleep 30 & wait'", expect_exit=0)],
        timeout_s=0.4,
    )
    assert not rep_to.results[0].passed and "timeout" in rep_to.results[0].reason


def test_b1_obscura_null_byte_safe() -> None:
    res = asyncio.run(fetch_with_obscura("https://example.com/\x00bad", timeout_s=5))
    assert res is None or not res.get("usable", False)


def test_b2_grounding_boundaries_negations_and_dispatch() -> None:
    assert not _DISPATCH_CMD_RE.search("curl -f https://example.com")
    assert _DISPATCH_CMD_RE.search("curl -F file=@a.txt https://example.com")
    m_sc = _SYSTEMCTL_CHANGE_RE.search("systemctl --now enable foo.service")
    assert m_sc and m_sc.group(2) == "foo.service" and "--user" not in m_sc.group(1).split()
    m_sc2 = _SYSTEMCTL_CHANGE_RE.search("systemctl --user restart bar.service")
    assert m_sc2 and m_sc2.group(2) == "bar.service" and "--user" in m_sc2.group(1).split()

    led_b = audit_claims("", "It has 8 GB RAM and a 5W charger.", [("run_command", True, "exit_code: 0\nRAM: 168 GB, adapter 65W")])
    assert "8 GB" in led_b.unbacked and "5W" in led_b.unbacked
    led_c = audit_claims("", "The file was sent successfully.", [("run_command", True, "exit_code: 0\ndone")])
    assert led_c.unbacked and not led_c.verified
    led_n = audit_claims("", "It was not sent successfully and never installed successfully.", [("run_command", True, "exit_code: 0")])
    assert not led_n.unbacked and not led_n.dispatched
    led_i = audit_claims("", "Successfully installed.", [("run_command", True, "exit_code: 0\n[VERIFY_READBACK: flatpak org.x.App -> NOT found after install]")])
    assert "Successfully installed" in led_i.unbacked
    led_i2 = audit_claims("", "Successfully installed.", [("run_command", True, "exit_code: 0\n[VERIFY_READBACK: flatpak org.x.App -> installed (rc=0 1.0)]")])
    assert "Successfully installed" in led_i2.verified
    led_t = audit_claims("", "All tests passed.", [("run_command", True, "exit_code: 0\necho pytest\nok\n")])
    assert "All tests passed" in led_t.unbacked
    led_t2 = audit_claims("", "All tests passed.", [("run_command", True, "exit_code: 0\n12 passed in 0.4s\n")])
    assert "All tests passed" in led_t2.verified

    # Numerical stability for large logprobs
    ent = compute_token_entropy_summary([{"text": "42", "logprob": 1000.0, "top_logprobs": [1000.0, 999.0]}])
    assert ent["mean_entropy"] is not None and ent["mean_prob"] == 1.0


def test_b2_headroom_internet_goldfish() -> None:
    big_log = "exit_code: 0\n" + "\n".join(f"line {i}: downloading package foo" for i in range(120))
    hr = compress_tool_output("run_command", big_log, kb=None)
    assert hr.compressed and hr.ref_id is None and "raw=" not in hr.text

    # edit_symbol must be preserved verbatim
    big_sym = "diff\n" + ("+ line\n" * 400)
    assert not compress_tool_output("edit_symbol", big_sym, kb=None).compressed

    # JSON detection must not misclassify `[INFO]` logs
    info_log = "[INFO] " + "\n".join(f"step {i}: downloading item" for i in range(120))
    hr_info = compress_tool_output("run_command", info_log, kb=None)
    assert hr_info.content_kind == "log"

    assert _domain_of("https://wikipedia.org/wiki/Test") == "wikipedia.org"
    assert _domain_of("https://www.wikipedia.org/wiki/Test") == "wikipedia.org"
    assert not _BLOCKED_BODY_RE.search("Configuring Cloudflare DNS and preventing CAPTCHA issues when access denied occurs")
    assert _BLOCKED_BODY_RE.search("Our systems have detected unusual traffic / automated queries.")

    assert not parse_goldfish_verdict("")["passed"]
    assert not parse_goldfish_verdict("{}")["passed"]
    assert not parse_goldfish_verdict('{"passed": "false"}')["passed"]
    assert not parse_goldfish_verdict("This failed to pass the checks")["passed"]
    pv = parse_goldfish_verdict('Intro:\n```json\n{"passed": false, "blind_risks": "oops"}\n```')
    assert not pv["passed"] and pv["blind_risks"] == []


def test_b2_b3_tools_cli_client_app_and_server_regex(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert len(json.dumps(TOOL_SCHEMAS)) < 9600
    assert _check_brace_balance("fn f<'a>(x: &'a str) -> char { let c = '{'; /* } */ // )\n  c }") is None
    assert _check_brace_balance('const s = "unclosed') is not None
    assert _check_brace_balance("/* unclosed") is not None

    cf = tmp_path / "foo.c"
    cf.write_text("struct Foo;\nint bar(int x); // comment\nvoid caller(void) {\n  bar(1);\n}\nint bar(int x)\n{\n  return x + 1;\n}\n")
    sym = extract_symbol_source(cf, "bar")
    assert sym["found"] and sym["start_line"] == 6
    assert not extract_symbol_source(cf, "Foo")["found"]

    pf = tmp_path / "mod.py"
    pf.write_text("class A:\n    def hi(self):\n        return 1\n")
    st = pf.stat()
    fs = {pf.resolve(): (st.st_mtime_ns, st.st_size)}
    er = _exec_edit_symbol({"path": str(pf), "symbol": "hi", "new_body": "def hi(self):\n    return 2\n"}, tmp_path, file_state=fs)
    assert er.ok and "    def hi(self):\n        return 2\n" in pf.read_text()

    # Empty edit_file target rejected; write_file None coerced to ""
    assert not _exec_edit_file({"path": str(pf), "target": "", "replacement": "x"}, tmp_path, file_state=fs).ok
    wf = tmp_path / "empty.txt"
    assert _exec_write_file({"path": str(wf), "content": None}, tmp_path, file_state=fs).ok
    assert wf.read_text() == ""

    # Tag survives truncation
    res_cmd = asyncio.run(_exec_run_command({"command": "python3 -c 'print(\"x\"*12000)' # kdeconnect-cli --share foo"}, tmp_path))
    assert "[DISPATCH_ONLY:" in res_cmd.output

    # Bad int args fail gracefully
    mem = BaymaxMemoryStore(state_root=tmp_path / ".bm")
    assert not asyncio.run(execute_tool("retrieve_raw", {"ref_id": "ccr:abc", "start_line": "oops"}, tmp_path, memory=mem)).ok
    assert not asyncio.run(execute_tool("kb_search", {"query": "x", "limit": "oops"}, tmp_path, memory=mem)).ok
    assert not asyncio.run(execute_tool("repo_map", {"max_files": "oops"}, tmp_path, memory=mem)).ok

    # Root .baymax-gates.json synced on ProjectPlan.save
    plan = ProjectPlan(
        job_id="j1",
        title="T",
        goal="G",
        root_dir=str(tmp_path),
        architecture_summary="",
        contracts={},
        milestones=[MilestoneSpec(id="m1", title="M", goal="g", files=["mod.py"], verify_cmd="true")],
    )
    plan.save(tmp_path / "tasks")
    assert len(load_gates(tmp_path)) == 1

    # CLI subparser does not overwrite parent flags
    p = build_parser()
    ns = p.parse_args(["--project", "/tmp/myproj", "--profile", "balanced", "chat"])
    assert ns.project == "/tmp/myproj" and ns.profile == "balanced"

    # Dangling symlink in projects root
    pr = tmp_path / "projects"
    pr.mkdir()
    (pr / "badlink").symlink_to(tmp_path / "nonexistent")
    monkeypatch.setenv("BAYMAX_PROJECTS_ROOT", str(pr))
    assert isinstance(list_projects(mem.root), list)

    # client.py regex + response_format checks
    assert resolve_adaptive_temperature("hello a/b") == 0.6
    assert resolve_adaptive_temperature("hello ./foo.py") == 0.15
    with pytest.raises(ValueError):
        build_chat_payload(
            model="m",
            messages=[{"role": "user", "content": "hi"}],
            thinking_level="off",
            tools=[{"type": "function", "function": {"name": "x"}}],
            response_format={"type": "json_object"},
        )

    # app.py orphan tool batch cleanup + undo_stack.clear()
    app = BaymaxTerminalApp(cwd=tmp_path, memory_store=mem)
    app.undo_stack.record(pf, "test")
    app.undo_stack.clear()
    assert app.undo_stack.entries == []
    app.messages = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "function": {"name": "a", "arguments": "{}"}}, {"id": "c2", "function": {"name": "b", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c1", "name": "a", "content": "ok"},
    ]
    assert app._sanitize_cancelled_history(0) == 0 and app.messages == []

    # _exec_fetch_url propagates blocked_challenge & usable
    import local_ai.tools as t_mod

    async def fake_blocked(url: str, **kw: object) -> dict[str, object]:
        return {
            "url": url,
            "domain": "x.com",
            "status_code": 200,
            "title": "Just a moment...",
            "content": "blocked",
            "usable": False,
            "blocked_challenge": True,
            "scrape_warning": "BLOCKED_CHALLENGE: test",
        }

    monkeypatch.setattr(t_mod, "fetch_url", fake_blocked)
    rf = asyncio.run(_exec_fetch_url({"url": "https://x.com"}, kb=None))
    data_f = json.loads(rf.output)
    assert not rf.ok and data_f.get("blocked_challenge") is True and data_f.get("usable") is False

    # openai_server.py tightened dangling-parameter strip keeps non-empty malformed tags
    server_dir_p = Path(__file__).resolve().parents[1] / "colibri" / "c"
    if not (server_dir_p / "openai_server.py").is_file():
        return
    server_dir = str(server_dir_p)
    if server_dir not in sys.path:
        sys.path.insert(0, server_dir)
    import openai_server as oas

    calls = oas.parse_qwen_tool_calls(
        "<tool_call><function=f><parameter=x>\n1\n</parameter>\n<parameter=force true</parameter></function></tool_call>",
        tools=[{"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {"x": {"type": "string"}}}}}],
    )
    assert calls[1] == [], f"non-empty malformed tag was silently stripped: {calls}"
    calls_empty = oas.parse_qwen_tool_calls(
        "<tool_call><function=f><parameter=x>\n1\n</parameter>\n<parameter=opt\n</parameter></function></tool_call>",
        tools=[{"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {"x": {"type": "string"}}}}}],
    )
    assert len(calls_empty[1]) == 1 and calls_empty[1][0]["function"]["name"] == "f"


def test_log_fixes_headroom_whitespace_ccr_cap_and_blank_chat(tmp_path: Path) -> None:
    # 1. Column-padded rpm-style table collapses horizontal whitespace and stays line-aligned under tight budget
    rows = [
        f"pkg-{i:03d}-1.0.0-1.fc45.x86_64                    Mon 21 Dec 2026 06:36:{i % 60:02d} PM IST"
        for i in range(180)
    ]
    raw = "exit_code: 0\n=== RPM Installed Packages ===\n" + "\n".join(rows)
    hr = compress_tool_output("run_command", raw, kb=None)
    assert hr.compressed and hr.new_chars <= 2600
    assert "                    " not in hr.text
    assert "retrieve_raw" not in hr.text
    # Ensure last body line before footer wasn't chopped mid-line
    body_lines = [ln for ln in hr.text.splitlines() if not ln.startswith("[headroom:")]
    assert body_lines[-1].endswith("PM IST"), f"tail chopped mid-line: {body_lines[-1]!r}"

    # 2. Default query_ccr_blob cap tightened from 4500 -> 2000
    kb = BaymaxKnowledgeBase(tmp_path / "kb.db")
    rid = kb.put_ccr_blob("ccr:rpm", "run_command", raw, hashlib.sha256(raw.encode()).hexdigest())
    qr = kb.query_ccr_blob(rid)
    assert qr["ok"] and len(qr["content"]) <= 2100

    # 3. _turn_tool_sizes initialized cleanly on BaymaxTerminalApp
    mem = BaymaxMemoryStore(state_root=tmp_path / ".bm")
    app = BaymaxTerminalApp(cwd=tmp_path, memory_store=mem)
    assert app._turn_tool_sizes == []


def test_turn_total_duration_footer(tmp_path: Path) -> None:
    import io
    from rich.console import Console
    from local_ai.app import _fmt_duration
    from local_ai.client import StreamEvent

    assert _fmt_duration(4.26) == "4.3s"
    assert _fmt_duration(65.2) == "1m 05.2s"

    async def scenario() -> None:
        buf = io.StringIO()
        mem = BaymaxMemoryStore(state_root=tmp_path / ".bm")
        app = BaymaxTerminalApp(
            base_url="http://127.0.0.1:19999",
            cwd=tmp_path,
            console=Console(file=buf, force_terminal=False, width=100),
            memory_store=mem,
        )
        app.status.online = True
        app.status.model_id = "baymax_v1_35b"

        async def fake_poll() -> None:
            return None

        async def fake_gate(*args: object, **kw: object) -> dict[str, object]:
            return {"ok": True, "head_loaded": False, "abstained": True, "answers": {}}

        async def fake_stream(**kw: object):
            yield StreamEvent(kind="content", text="Hello there!")
            yield StreamEvent(kind="usage", usage={"prompt_tokens": 10, "completion_tokens": 3})

        app.client.fetch_status = fake_poll  # type: ignore[method-assign]
        app.client.eval_baymax_gate = fake_gate  # type: ignore[method-assign]
        app.client.stream_chat = fake_stream  # type: ignore[method-assign]

        await app.handle_user_input("hi")
        out = buf.getvalue()
        assert " · total " in out, f"missing total duration in footer: {out!r}"

    asyncio.run(scenario())


def test_gui_version_probe_guard(tmp_path: Path) -> None:
    from local_ai.tools import _guard_gui_version_probe

    # Standalone flatpak run --version rewrites cleanly to flatpak info <app_id>
    safe, note = _guard_gui_version_probe("flatpak run org.telegram.desktop --version")
    assert safe == "flatpak info org.telegram.desktop" and note and "SAFE_VERSION_CHECK" in note
    safe_u, _ = _guard_gui_version_probe("timeout 5 flatpak run --user org.telegram.desktop -v 2>&1")
    assert safe_u == "flatpak info --user org.telegram.desktop"

    # Normal launch (no version flag) and --command are NOT blocked
    assert _guard_gui_version_probe("flatpak run org.telegram.desktop") == (None, None)
    assert _guard_gui_version_probe("flatpak run --command=sh org.telegram.desktop --version") == (None, None)
    assert _guard_gui_version_probe('echo "telegram-desktop --version"') == (None, None)

    # Compound command & bare GUI binary --version are blocked
    bad_c, msg_c = _guard_gui_version_probe("echo ok && flatpak run org.telegram.desktop --version")
    assert bad_c is None and msg_c and "flatpak info org.telegram.desktop" in msg_c
    bad_b, msg_b = _guard_gui_version_probe("telegram-desktop --version")
    assert bad_b is None and msg_b and "blocked" in msg_b

    # End-to-end _exec_run_command never launches bare GUI binary
    res = asyncio.run(_exec_run_command({"command": "telegram-desktop --version"}, tmp_path))
    assert not res.ok and "blocked" in res.output.lower()



