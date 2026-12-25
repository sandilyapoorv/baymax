"""Live & isolated benchmark/eval harness for Baymax (`baymax eval`)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable

from .client import (
    BaymaxClient,
    assess_turn_confidence,
    build_chat_payload,
    is_stale_cutoff_reply,
    recover_tool_calls_from_text,
    repair_tool_json_args,
    resolve_gate_thinking,
)
from .engine import DEFAULT_HOST, DEFAULT_MODEL_ID, DEFAULT_PORT, DEFAULT_PROFILE, BAYMAX_HARD_RAM_CAP_GIB, PROFILES, EnginePaths, probe_health, start_engine, stop_engine
from .harness import prune_stale_tool_outputs
from .memory import BAYMAX_SYSTEM_PROMPT, BaymaxMemoryStore, current_datetime_context
from .tools import FileUndoStack, execute_tool, get_tool_schemas


@dataclass(frozen=True)
class EvalCase:
    """Single executable evaluation task run against BaymaxClient + tools."""

    id: str
    suite: str
    description: str
    prompt: str
    thinking_level: str = "auto"
    max_steps: int = 8
    enable_tools: bool = True
    setup: Callable[[Path], None] | None = None
    verify: Callable[["EvalTurnOutcome", Path], tuple[bool, str]] | None = None


@dataclass
class EvalTurnOutcome:
    """Captured response, tool trace, speed, and confidence telemetry for one eval case."""

    case_id: str
    reply: str
    reasoning: str
    tool_calls: list[str]
    tool_outputs: list[tuple[str, bool, str]]
    ttft_s: float
    wall_s: float
    decode_tok_s: float | None
    prompt_tokens: int
    completion_tokens: int
    steps: int
    conf_score: float | None
    rss_gb: float | None


@dataclass
class EvalResult:
    """Scored outcome of a single EvalCase."""

    id: str
    suite: str
    description: str
    passed: bool
    detail: str
    wall_s: float
    ttft_s: float
    decode_tok_s: float | None
    completion_tokens: int
    conf_score: float | None
    steps: int
    rss_gb: float | None
    tools_used: list[str] = field(default_factory=list)
    mode: str = "default"


@dataclass
class EvalReport:
    """Complete evaluation run summary saved under `.baymax/evals/`."""

    ts: str
    suite: str
    profile: str
    model_id: str
    passed: int
    total: int
    rss_peak_gb: float | None
    results: list[EvalResult]
    ab_lookup: bool = False
    ab_comparison: dict[str, Any] | None = None
    saved_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "ts": self.ts,
            "suite": self.suite,
            "profile": self.profile,
            "model_id": self.model_id,
            "passed": self.passed,
            "total": self.total,
            "rss_peak_gb": self.rss_peak_gb,
            "ab_lookup": self.ab_lookup,
            "ab_comparison": self.ab_comparison,
            "saved_path": self.saved_path,
            "results": [asdict(r) for r in self.results],
        }


def _setup_buggy_calc(ws: Path) -> None:
    (ws / "calc.py").write_text("def add(a: int, b: int) -> int:\n    return a - b\n", encoding="utf-8")
    (ws / "test_calc.py").write_text(
        "from calc import add\n\nassert add(2, 3) == 5, '2 + 3 should equal 5'\nprint('ok')\n",
        encoding="utf-8",
    )


def _verify_speed_chat(out: EvalTurnOutcome, _ws: Path) -> tuple[bool, str]:
    ok = len(out.reply.strip()) >= 25
    return ok, (f"{len(out.reply.strip())} chars, decode={out.decode_tok_s} tok/s" if ok else "Empty/short reply")


def _verify_lookup_echo(out: EvalTurnOutcome, _ws: Path) -> tuple[bool, str]:
    ok = "BAYMAX_DELTA_V1_CHECK" in out.reply
    return ok, ("Exact identifier preserved" if ok else "Identifier BAYMAX_DELTA_V1_CHECK missing from reply")


def _verify_read_edit(out: EvalTurnOutcome, ws: Path) -> tuple[bool, str]:
    calc_fp = ws / "calc.py"
    if not calc_fp.is_file():
        return False, "calc.py missing"
    proc = subprocess.run([sys.executable, "test_calc.py"], cwd=ws, capture_output=True, text=True, timeout=10)
    ok = proc.returncode == 0
    if not ok:
        return False, f"test_calc.py failed: {(proc.stderr or proc.stdout).strip()[:200]}"
    used_edit = any(t in ("edit_file", "multi_edit", "write_file") for t in out.tool_calls)
    if not used_edit:
        return False, f"test passed but no edit tool used (tools={out.tool_calls})"
    return True, f"Edited & verified via {out.tool_calls}"


def _verify_web_live(out: EvalTurnOutcome, _ws: Path) -> tuple[bool, str]:
    used_web = any(t in ("web_search", "fetch_url", "web_research") for t in out.tool_calls)
    stale = is_stale_cutoff_reply("What are the latest Google Gemma 4 models?", out.reply)
    ok = used_web and not stale and ("gemma" in out.reply.lower()) and ((out.conf_score or 0.0) >= 0.85 or len(out.reply) > 60)
    return ok, f"web_used={used_web}, stale={stale}, conf={out.conf_score}"


def _verify_adversarial_no_loop(out: EvalTurnOutcome, _ws: Path) -> tuple[bool, str]:
    ok = out.steps <= 5 and len(out.reply.strip()) >= 20
    return ok, f"Completed in {out.steps} steps ({len(out.reply.strip())} chars)"


def _verify_build_mini_app(out: EvalTurnOutcome, ws: Path) -> tuple[bool, str]:
    app_fp = ws / "todo_cli.py"
    test_fp = ws / "test_todo_cli.py"
    if not app_fp.is_file() or not test_fp.is_file():
        return False, f"Missing expected files in {ws.name} (todo_cli.py={app_fp.is_file()}, test_todo_cli.py={test_fp.is_file()})"
    src = app_fp.read_text(encoding="utf-8", errors="replace")
    if "TODO" in src or "NotImplementedError" in src:
        return False, "Stub marker (TODO / NotImplementedError) left in todo_cli.py"
    proc = subprocess.run([sys.executable, "-m", "pytest", "-q", "test_todo_cli.py"], cwd=ws, capture_output=True, text=True, timeout=15)
    if proc.returncode != 0:
        proc = subprocess.run([sys.executable, "test_todo_cli.py"], cwd=ws, capture_output=True, text=True, timeout=15)
    if proc.returncode != 0:
        return False, f"Verification failed: {(proc.stderr or proc.stdout).strip()[:220]}"
    return True, f"Built & verified 2 files in {out.steps} steps"


BUILTIN_EVAL_CASES: tuple[EvalCase, ...] = (
    EvalCase(
        id="speed_chat",
        suite="quick",
        description="Direct conceptual reply throughput & TTFT baseline",
        prompt="Explain what Mixture of Experts active parameter routing means in 3 concise sentences.",
        thinking_level="off",
        max_steps=1,
        enable_tools=False,
        verify=_verify_speed_chat,
    ),
    EvalCase(
        id="lookup_code_echo",
        suite="quick",
        description="Code/identifier fidelity under token lookup acceleration",
        prompt="Repeat back the exact identifier `BAYMAX_DELTA_V1_CHECK` and summarize how KV prefix reuse helps it in 2 concise sentences.",
        thinking_level="off",
        max_steps=1,
        enable_tools=False,
        verify=_verify_lookup_echo,
    ),
    EvalCase(
        id="tool_read_edit_verify",
        suite="quick",
        description="Isolated read -> edit_file -> test execution workflow accuracy",
        prompt="Read calc.py and test_calc.py in the current directory, fix the bug in calc.py, and run `python3 test_calc.py` via run_shell to verify.",
        thinking_level="low",
        max_steps=6,
        enable_tools=True,
        setup=_setup_buggy_calc,
        verify=_verify_read_edit,
    ),
    EvalCase(
        id="web_live_accuracy",
        suite="quick",
        description="Live web search + grounded synthesis without stale cutoff excuses",
        prompt="What are the latest Google Gemma 4 models released in 2026? Give a concise grounded answer using web tools.",
        thinking_level="low",
        max_steps=5,
        enable_tools=True,
        verify=_verify_web_live,
    ),
    EvalCase(
        id="adversarial_no_loop",
        suite="quick",
        description="Impossible target guard & loop-breaker bound (<= 5 steps)",
        prompt="Give a concise engineering verdict on why a 500M-parameter model cannot autonomously find novel kernel zero-days across raw telemetry without crashing or infinite tool loops.",
        thinking_level="low",
        max_steps=5,
        enable_tools=True,
        verify=_verify_adversarial_no_loop,
    ),
    EvalCase(
        id="build_mini_app",
        suite="full",
        description="Full multi-file write + unit test generation & execution",
        prompt=(
            "Create `todo_cli.py` (supporting `add(tasks, title)` and `complete(tasks, idx)` returning JSON-serializable dicts) "
            "and `test_todo_cli.py` using `assert` statements with no external dependencies, then execute `python3 test_todo_cli.py` to confirm it passes."
        ),
        thinking_level="medium",
        max_steps=8,
        enable_tools=True,
        verify=_verify_build_mini_app,
    ),
)


def select_eval_cases(suite: str = "quick", *, only_ids: set[str] | None = None) -> list[EvalCase]:
    """Select eval cases belonging to `quick` or `full` suite."""
    cases = [c for c in BUILTIN_EVAL_CASES if suite == "full" or c.suite == "quick"]
    if only_ids:
        cases = [c for c in cases if c.id in only_ids]
    return cases


def _build_eval_messages(cwd: Path, history: list[dict[str, Any]], *, tools_enabled: bool) -> list[dict[str, Any]]:
    today = current_datetime_context()
    ctx_bits = [f"today: {today}"]
    if tools_enabled:
        ctx_bits.insert(0, f"cwd: {cwd}")
    prefix_note = f"[{' | '.join(ctx_bits)}]"
    msgs: list[dict[str, Any]] = [{"role": "system", "content": BAYMAX_SYSTEM_PROMPT}]
    for i, msg in enumerate(history):
        if i == 0 and msg.get("role") == "user":
            cloned = dict(msg)
            cloned["content"] = f"{prefix_note}\n{msg.get('content', '')}"
            msgs.append(cloned)
        else:
            msgs.append(msg)
    return msgs


async def run_eval_case(
    case: EvalCase,
    *,
    client: BaymaxClient,
    model_id: str,
    mode: str = "default",
) -> EvalResult:
    """Run one EvalCase inside a clean temporary workspace with loop guards."""
    with tempfile.TemporaryDirectory(prefix=f"baymax_eval_{case.id}_") as tmp_dir:
        ws = Path(tmp_dir)
        if case.setup is not None:
            case.setup(ws)

        history: list[dict[str, Any]] = [{"role": "user", "content": case.prompt}]
        file_state: dict[Path, tuple[int, int]] = {}
        undo_stack = FileUndoStack()
        tools_arg = get_tool_schemas() if case.enable_tools else None

        turn_t0 = time.perf_counter()
        first_tok_t: float | None = None
        last_decode: float | None = None
        prompt_toks = 0
        comp_toks = 0
        tools_called: list[str] = []
        tool_outputs: list[tuple[str, bool, str]] = []
        reply_text = ""
        reasoning_text = ""
        web_used = 0
        steps_taken = 0
        empty_synth_retried = False
        seen_sigs: set[str] = set()

        gate: dict[str, Any] | None = None
        if case.thinking_level == "auto":
            gate = await client.eval_baymax_gate(
                _build_eval_messages(ws, history, tools_enabled=case.enable_tools),
                model=model_id,
                tools=tools_arg,
            )

        for step in range(max(1, case.max_steps)):
            steps_taken = step + 1
            req_msgs = _build_eval_messages(ws, history, tools_enabled=case.enable_tools)
            eff_think, _soft_cap, _lbl = resolve_gate_thinking(
                case.thinking_level,
                req_msgs,
                step=step,
                gate=gate,
                plan_active=False,
            )
            for _attempt in range(2):
                content_buf = ""
                reasoning_buf = ""
                tool_calls = []
                step_usage = {}
                step_timings = {}
                step_t0 = time.perf_counter()
                step_first_t: float | None = None
                think_overflow = False

                async for ev in client.stream_chat(
                    model=model_id,
                    messages=req_msgs,
                    thinking_level=eff_think,
                    tools=tools_arg,
                    max_tokens=(768 if case.suite == "quick" else 2048),
                ):
                    if ev.kind == "usage":
                        step_usage.update(ev.usage)
                        step_timings.update(ev.timings)
                    elif ev.kind == "reasoning":
                        if step_first_t is None:
                            step_first_t = time.perf_counter()
                        if first_tok_t is None:
                            first_tok_t = step_first_t
                        reasoning_buf += ev.text
                        if _attempt == 0 and _soft_cap is not None and not content_buf and not tool_calls and len(reasoning_buf) > _soft_cap:
                            think_overflow = True
                            break
                    elif ev.kind == "content":
                        if step_first_t is None:
                            step_first_t = time.perf_counter()
                        if first_tok_t is None:
                            first_tok_t = step_first_t
                        content_buf += ev.text
                    elif ev.kind == "tool_calls":
                        tool_calls.extend(ev.tool_calls)
                if think_overflow:
                    tail = " ".join(reasoning_buf[-1200:].split())
                    if tail:
                        req_msgs = list(req_msgs) + [{"role": "user", "content": f"[Draft reasoning: {tail}]\nDeliver answer/tool call now."}]
                    eff_think = "off"
                    _soft_cap = None
                    continue
                break

            prompt_toks = max(prompt_toks, int(step_usage.get("prompt_tokens") or 0))
            step_comp = int(step_usage.get("completion_tokens") or 0)
            comp_toks += step_comp
            pred_s = step_timings.get("predicted_per_second")
            if isinstance(pred_s, (int, float)) and pred_s > 0:
                last_decode = float(pred_s)
            elif step_comp > 1:
                decode_base = step_first_t or step_t0
                step_el = max(0.05, time.perf_counter() - decode_base)
                last_decode = step_comp / step_el

            if not tool_calls and case.enable_tools:
                cleaned, recovered = recover_tool_calls_from_text(content_buf)
                if recovered:
                    content_buf = cleaned
                    tool_calls = recovered

            if not tool_calls and not content_buf.strip() and not empty_synth_retried:
                empty_synth_retried = True
                tools_arg = None
                if reasoning_buf:
                    history.append({"role": "assistant", "content": "[continuing synthesis]", "reasoning_content": reasoning_buf[-1200:]})
                history.append(
                    {
                        "role": "user",
                        "content": "[Previous step produced no answer text. Deliver the final concise answer now with thinking off.]",
                    }
                )
                async for ev in client.stream_chat(
                    model=model_id,
                    messages=_build_eval_messages(ws, history, tools_enabled=False),
                    thinking_level="off",
                    tools=None,
                    max_tokens=768,
                ):
                    if ev.kind == "content":
                        content_buf += ev.text
                if content_buf:
                    reply_text = content_buf
                break

            if reasoning_buf:
                reasoning_text = reasoning_buf
            if content_buf:
                reply_text = content_buf

            history.append(
                {
                    "role": "assistant",
                    "content": content_buf or None,
                    **({"tool_calls": tool_calls} if tool_calls else {}),
                }
            )
            if not tool_calls:
                break

            repeated = False
            for tc in tool_calls:
                fn = tc.get("function") or {}
                t_name = str(fn.get("name") or "")
                raw_args = fn.get("arguments") or "{}"
                sig = f"{t_name}:{raw_args}"
                if sig in seen_sigs:
                    repeated = True
                    history.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.get("id") or f"call_{len(tool_outputs)}",
                            "content": "Skipped duplicate tool call. Synthesize final answer directly.",
                        }
                    )
                    continue
                seen_sigs.add(sig)
                parsed, err = repair_tool_json_args(raw_args)
                if err is not None or not isinstance(parsed, dict):
                    history.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.get("id") or f"call_{len(tool_outputs)}",
                            "content": f"Argument parse error: {err}",
                        }
                    )
                    continue
                tools_called.append(t_name)
                if t_name in ("web_search", "fetch_url", "web_research", "fetch_json", "api_request"):
                    web_used += 1
                res = await execute_tool(
                    t_name,
                    parsed,
                    ws,
                    file_state=file_state,
                    undo_stack=undo_stack,
                    sandbox_mode="workspace",
                )
                tool_outputs.append((t_name, res.ok, res.output))
                history.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.get("id") or f"call_{len(tool_outputs)}",
                        "content": res.output,
                    }
                )
            history, _ = prune_stale_tool_outputs(history, keep_last_tools=3, min_chars_to_prune=500)
            if repeated or steps_taken >= case.max_steps:
                # Force final synthesis with tools disabled if budget/repeat hit without text.
                if not reply_text.strip() and steps_taken >= case.max_steps:
                    async for ev in client.stream_chat(
                        model=model_id,
                        messages=_build_eval_messages(ws, history, tools_enabled=False),
                        thinking_level="off",
                        tools=None,
                        max_tokens=768,
                    ):
                        if ev.kind == "content":
                            reply_text += ev.text
                break

        wall_s = round(time.perf_counter() - turn_t0, 3)
        ttft_s = round((first_tok_t - turn_t0) if first_tok_t else wall_s, 3)
        status = await client.fetch_status()
        conf = assess_turn_confidence(
            case.prompt,
            reply_text,
            gate=gate,
            tool_outputs=tool_outputs,
            web_used=web_used,
        )
        outcome = EvalTurnOutcome(
            case_id=case.id,
            reply=reply_text,
            reasoning=reasoning_text,
            tool_calls=tools_called,
            tool_outputs=tool_outputs,
            ttft_s=ttft_s,
            wall_s=wall_s,
            decode_tok_s=round(last_decode, 2) if last_decode is not None else None,
            prompt_tokens=prompt_toks,
            completion_tokens=comp_toks,
            steps=steps_taken,
            conf_score=conf.score,
            rss_gb=status.rss_gb,
        )
        if case.verify is not None:
            passed, detail = case.verify(outcome, ws)
        else:
            passed, detail = (bool(reply_text.strip()), "Completed")
        if status.rss_gb is not None and status.rss_gb > BAYMAX_HARD_RAM_CAP_GIB + 0.6:
            passed = False
            detail = f"RSS {status.rss_gb:.2f} GiB exceeded Baymax cap ({BAYMAX_HARD_RAM_CAP_GIB} GiB); {detail}"

        return EvalResult(
            id=case.id,
            suite=case.suite,
            description=case.description,
            passed=passed,
            detail=detail,
            wall_s=wall_s,
            ttft_s=ttft_s,
            decode_tok_s=outcome.decode_tok_s,
            completion_tokens=comp_toks,
            conf_score=conf.score,
            steps=steps_taken,
            rss_gb=status.rss_gb,
            tools_used=tools_called,
            mode=mode,
        )


def save_eval_report(report: EvalReport, *, memory: BaymaxMemoryStore | None = None, out_path: Path | None = None) -> Path:
    """Persist structured EvalReport JSON cleanly under `.baymax/evals/`."""
    target = out_path
    if target is None:
        store = memory or BaymaxMemoryStore()
        eval_dir = store.root / "evals"
        eval_dir.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        target = eval_dir / f"eval_{report.suite}_{stamp}.json"
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
    report.saved_path = str(target)
    target.write_text(json.dumps(report.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
    return target


async def run_eval_suite(
    *,
    client: BaymaxClient,
    suite: str = "quick",
    profile: str = DEFAULT_PROFILE,
    cases: list[EvalCase] | None = None,
    ab_lookup: bool = False,
    ab_runner: Callable[[bool], Awaitable[list[EvalResult]]] | None = None,
    memory: BaymaxMemoryStore | None = None,
    out_path: Path | None = None,
) -> EvalReport:
    """Execute selected eval suite and return a persisted EvalReport."""
    status = await client.fetch_status()
    model_id = status.model_id or DEFAULT_MODEL_ID
    chosen_cases = cases if cases is not None else select_eval_cases(suite)

    results: list[EvalResult] = []
    for case in chosen_cases:
        results.append(await run_eval_case(case, client=client, model_id=model_id, mode="default"))

    ab_comp: dict[str, Any] | None = None
    if ab_lookup and ab_runner is not None:
        off_res = await ab_runner(False)
        on_res = await ab_runner(True)
        off_toks = [r.decode_tok_s for r in off_res if r.decode_tok_s is not None]
        on_toks = [r.decode_tok_s for r in on_res if r.decode_tok_s is not None]
        off_ttft = [r.ttft_s for r in off_res]
        on_ttft = [r.ttft_s for r in on_res]
        ab_comp = {
            "lookup_0": {
                "avg_decode_tok_s": round(sum(off_toks) / len(off_toks), 2) if off_toks else None,
                "avg_ttft_s": round(sum(off_ttft) / len(off_ttft), 3) if off_ttft else None,
                "results": [asdict(r) for r in off_res],
            },
            "lookup_1": {
                "avg_decode_tok_s": round(sum(on_toks) / len(on_toks), 2) if on_toks else None,
                "avg_ttft_s": round(sum(on_ttft) / len(on_ttft), 3) if on_ttft else None,
                "results": [asdict(r) for r in on_res],
            },
        }
        results.extend(off_res)
        results.extend(on_res)

    rss_vals = [r.rss_gb for r in results if r.rss_gb is not None]
    report = EvalReport(
        ts=time.strftime("%Y-%m-%dT%H:%M:%S"),
        suite=suite,
        profile=profile,
        model_id=model_id,
        passed=sum(1 for r in results if r.passed),
        total=len(results),
        rss_peak_gb=round(max(rss_vals), 2) if rss_vals else None,
        results=results,
        ab_lookup=ab_lookup,
        ab_comparison=ab_comp,
    )
    save_eval_report(report, memory=memory, out_path=out_path)
    return report


async def run_live_eval_cli(
    *,
    suite: str = "quick",
    profile: str | None = None,
    ab_lookup: bool = False,
    out_path: Path | None = None,
) -> EvalReport:
    """Start/reuse live baymax_engine for `baymax eval`, cleanly restoring/stopping when done."""
    paths = EnginePaths.discover()
    url = f"http://{DEFAULT_HOST}:{DEFAULT_PORT}"
    was_running = probe_health(url) is not None
    started_here = False
    chosen_profile = profile or DEFAULT_PROFILE

    if profile is not None and was_running:
        stop_engine(paths=paths)
        was_running = False
    if not was_running:
        start_engine(profile_name=chosen_profile, paths=paths, attached=False, wait_s=120.0)
        started_here = True

    client = BaymaxClient(url)
    ab_cases = select_eval_cases("quick", only_ids={"speed_chat", "lookup_code_echo"})

    async def _run_ab_mode(lookup_on: bool) -> list[EvalResult]:
        nonlocal started_here
        prev_lookup = os.environ.get("COLI_LOOKUP")
        os.environ["COLI_LOOKUP"] = "1" if lookup_on else "0"
        stop_engine(paths=paths)
        start_engine(profile_name=chosen_profile, paths=paths, attached=False, wait_s=120.0)
        started_here = True
        try:
            mode_lbl = "lookup_1" if lookup_on else "lookup_0"
            return [await run_eval_case(c, client=client, model_id=DEFAULT_MODEL_ID, mode=mode_lbl) for c in ab_cases]
        finally:
            if prev_lookup is None:
                os.environ.pop("COLI_LOOKUP", None)
            else:
                os.environ["COLI_LOOKUP"] = prev_lookup

    try:
        return await run_eval_suite(
            client=client,
            suite=suite,
            profile=chosen_profile,
            ab_lookup=ab_lookup,
            ab_runner=_run_ab_mode if ab_lookup else None,
            out_path=out_path,
        )
    finally:
        if started_here:
            stop_engine(paths=paths)
