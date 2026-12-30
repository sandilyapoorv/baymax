"""Unified CLI entrypoint (`baymax`) for Baymax ♥ local engine & direct terminal UI."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Any

from .app import ACCENT_HEX, BRAND_NAME, DIVI_RICH_THEME, BaymaxTerminalApp
from .baymax_head import DEFAULT_CALIBRATION_ROWS, DEFAULT_HEAD_SPECS, recalibrate_bmhd_from_logs
from .client import APP_THINKING_MODES, THINKING_LEVELS, BaymaxClient
from .evals import run_live_eval_cli
from .memory import BAYMAX_SYSTEM_PROMPT, BaymaxMemoryStore
from .onboarding import (
    BAYMAX_CREATOR_TAG,
    BAYMAX_VERSION,
    detect_host_hardware,
    estimate_model_speeds,
    load_user_profile,
    render_hardware_and_speed_table,
    run_onboarding_wizard,
)
from .tools import TOOL_SCHEMAS
from .engine import (
    BAYMAX_ENGINE_DISPLAY,
    BAYMAX_MODEL_DISPLAY,
    DEFAULT_HOST,
    DEFAULT_MODEL_ID,
    DEFAULT_PORT,
    DEFAULT_PROFILE,
    PROFILES,
    EnginePaths,
    ProfileName,
    apply_and_build_native,
    engine_status_snapshot,
    install_abliterated_model,
    model_status_snapshot,
    probe_health,
    set_active_model,
    start_engine,
    stop_engine,
)
from .hardware import discover_topology, install_desktop_entry, pin_process_to_cpus, plan_device_placement
from .jarvis import (
    DEFAULT_JARVIS_HOST,
    DEFAULT_JARVIS_PORT,
    DEFAULT_JARVIS_TIER,
    JARVIS_MODELS,
    JarvisTier,
    capture_screenshot,
    download_jarvis_model,
    encode_image_data_url,
    jarvis_status_snapshot,
    resolve_jarvis_spec,
    start_jarvis_server,
    stop_jarvis_server,
)
from .permissions import PermissionMode


def _add_tui_args(parser: argparse.ArgumentParser, *, suppress_defaults: bool = False) -> None:
    def _d(val: Any) -> Any:
        return argparse.SUPPRESS if suppress_defaults else val

    parser.add_argument("--url", default=_d(f"http://{DEFAULT_HOST}:{DEFAULT_PORT}"), help="baymax_engine gateway URL")
    parser.add_argument("--api-key", default=_d("local"), help="API key if COLI_API_KEY is set")
    parser.add_argument("--model", default=_d(None), help="Override model ID")
    parser.add_argument("--cwd", default=_d("."), help="Working directory for device tools")
    parser.add_argument("--project", default=_d(None), help="Open an explicit project folder and map it into kb.db")
    parser.add_argument("--scratch", action="store_true", default=_d(False), help="No-project mode: create a random isolated workspace folder")
    parser.add_argument("--all-chat", action="store_true", default=_d(False), help="System-wide all-chat mode ($HOME)")
    parser.add_argument("--thinking", choices=APP_THINKING_MODES, default=_d("auto"), help="Initial thinking mode (auto, off, low, medium, high, xhigh)")
    parser.add_argument(
        "--mode",
        choices=[m.value for m in PermissionMode],
        default=_d(PermissionMode.AUTO_READ.value),
        help="Tool permission mode",
    )
    parser.add_argument(
        "--profile",
        choices=list(PROFILES),
        default=_d(DEFAULT_PROFILE),
        help=f"RAM/speed engine profile (default: {DEFAULT_PROFILE})",
    )
    parser.add_argument(
        "--no-auto-start",
        action="store_true",
        default=_d(False),
        help="Do not auto-start local engine if gateway is offline",
    )
    parser.add_argument(
        "--keep-daemon",
        action="store_true",
        default=_d(False),
        help="Keep auto-started engine resident after exiting chat (default auto-frees RAM on exit)",
    )
    parser.add_argument(
        "--inline",
        action="store_true",
        default=_d(False),
        help="Use direct-in-terminal UI (default)",
    )
    parser.add_argument(
        "--full-tui",
        action="store_true",
        default=_d(False),
        help="Use legacy full-screen Textual TUI instead of direct terminal UI",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="baymax",
        description=f"{BAYMAX_CREATOR_TAG} — local-first autonomous terminal coding agent & {BAYMAX_ENGINE_DISPLAY}",
    )
    parser.add_argument("--version", action="version", version=f"Baymax ♥ v{BAYMAX_VERSION} — made by Apoorv Sandilya")
    parser.add_argument("--no-setup", action="store_true", help="Skip first-run interactive onboarding wizard")
    _add_tui_args(parser)
    sub = parser.add_subparsers(dest="command")

    p_setup = sub.add_parser("setup", help="Run interactive onboarding, model selector & hardware speed estimator")
    p_setup.add_argument("--status", action="store_true", help="Show detected hardware & estimated tok/s table without prompting")

    p_tui = sub.add_parser("chat", help="Launch Baymax ♥ directly in terminal (default)")
    _add_tui_args(p_tui, suppress_defaults=True)

    p_gui = sub.add_parser("gui", help="Launch lightweight native Qt6 desktop GUI for Baymax ♥ (<200 MB RAM)")
    _add_tui_args(p_gui, suppress_defaults=True)

    p_start = sub.add_parser("start", help="Start Baymax ♥ engine with 12.5 GiB RAM cap & P/E segmentation")
    p_start.add_argument("--profile", choices=list(PROFILES), default=DEFAULT_PROFILE)
    p_start.add_argument("--host", default=DEFAULT_HOST)
    p_start.add_argument("--port", type=int, default=DEFAULT_PORT)
    p_start.add_argument("--wait", type=float, default=60.0)

    p_stop = sub.add_parser("stop", help="Stop local gateway and engine cleanly")
    p_stop.add_argument("--port", type=int, default=DEFAULT_PORT)

    p_status = sub.add_parser("status", help="Show engine status, RAM usage, and live P/E core affinity")
    p_status.add_argument("--port", type=int, default=DEFAULT_PORT)
    p_status.add_argument("--json", action="store_true")

    p_hw = sub.add_parser("hardware", help="Inspect CPU P/E topology, ISA, power profile, and compiler tools")
    p_hw.add_argument("--json", action="store_true")

    p_build = sub.add_parser("build", help=f"Compile native AVX-VNNI {BAYMAX_ENGINE_DISPLAY} (`-march=native -flto`)")
    p_build.add_argument("--clean", action="store_true")

    p_bench = sub.add_parser("bench", help="Run a warm throughput & affinity benchmark")
    p_bench.add_argument("--profile", choices=list(PROFILES), default=None, help="Restart under this profile first")
    p_bench.add_argument("--tokens", type=int, default=96)
    p_bench.add_argument("--prompt", default="Write a concise 4-line Python function to compute Fibonacci numbers iteratively.")

    p_model = sub.add_parser("model", help=f"Inspect, download, import/pack, and switch {BAYMAX_MODEL_DISPLAY} weights")
    p_model.add_argument("action", nargs="?", choices=("status", "install", "use"), default="status")
    p_model.add_argument("target", nargs="?", default=None, help="Model folder name when action is `use`")
    p_model.add_argument("--keep-old", action="store_true", help=argparse.SUPPRESS)
    p_model.add_argument("--pack", action="store_true", help="Repack experts into 1-seek model pack after download")

    p_eval = sub.add_parser("eval", help=f"Run live/isolated benchmark & accuracy suite on {BAYMAX_MODEL_DISPLAY}")
    p_eval.add_argument("--suite", choices=("quick", "full"), default="quick", help="Benchmark scope (default: quick)")
    p_eval.add_argument("--profile", choices=list(PROFILES), default=None, help="Restart engine under this profile")
    p_eval.add_argument("--ab-lookup", action="store_true", help="Compare COLI_LOOKUP=1 vs COLI_LOOKUP=0 on throughput tasks")
    p_eval.add_argument("--out", type=Path, default=None, help="Explicit JSON report output path")
    p_eval.add_argument("--json", action="store_true")

    p_gate = sub.add_parser("gate", help="Inspect gate telemetry or recalibrate Option B baymax_gate.bin")
    p_gate.add_argument("action", nargs="?", choices=("stats", "recalibrate"), default="stats")
    p_gate.add_argument("--from-logs", action="store_true", help="Merge real turn telemetry from gate_logs.jsonl")
    p_gate.add_argument("--logs", type=Path, default=None, help="Explicit gate_logs.jsonl path")
    p_gate.add_argument("--from-cache", action="store_true", help="Use cached hidden vectors without querying the engine")
    p_gate.add_argument("--dry-run", action="store_true", help="Report calibrated OOF accuracy without modifying baymax_gate.bin")
    p_gate.add_argument("--out", type=Path, default=None, help="Output BMHD binary path")
    p_gate.add_argument("--json", action="store_true")

    p_desk = sub.add_parser("desktop", help="Install KDE launcher entry (~/.local/share/applications/baymax.desktop) & shortcut")
    p_desk.add_argument("--shortcut", default=None, help="Optional KDE global shortcut, e.g. 'Meta+B', 'copilot', or 'Assistant'")
    p_desk.add_argument("--copilot", action="store_true", help="Bind Baymax directly to your laptop's Copilot key (Meta+Shift+F23 / Meta+Shift+Touchpad Off)")
    p_desk.add_argument("--gui", action="store_true", help="Launch the lightweight native Qt6 desktop GUI instead of Konsole terminal")
    p_desk.add_argument("--json", action="store_true")

    sub.add_parser("jarvis", add_help=False, help="Fast Jarvis sidekick via llama.cpp (2B/4B + screenshot)")

    return parser


def _cmd_hardware(as_json: bool) -> int:
    topo = discover_topology()
    plan = plan_device_placement(topo)
    if as_json:
        from dataclasses import asdict
        payload = asdict(topo)
        payload["placement"] = plan.to_dict()
        print(json.dumps(payload, indent=2))
        return 0
    for line in topo.summary_lines():
        print(line)
    for line in plan.summary_lines():
        print(line)
    if not topo.native_build_ready:
        pkgs = " ".join(topo.missing_dnf_packages)
        print(f"\nInstall native C toolchain to compile AVX-VNNI binary:\n  sudo dnf install -y {pkgs} && baymax build")
    return 0


def _cmd_status(port: int, as_json: bool) -> int:
    snap = engine_status_snapshot(port=port)
    if as_json:
        print(json.dumps(snap, indent=2))
        return 0
    print(f"Engine:           {BAYMAX_ENGINE_DISPLAY} ({snap['url']})")
    print(f"Status:           {'online' if snap['online'] else 'offline'}")
    print(f"Active profile:   {snap['profile']}")
    print(f"Binary:           {BAYMAX_ENGINE_DISPLAY} ({'native AVX-VNNI' if snap['using_custom_native'] else 'fallback'})")
    health = snap.get("health") or {}
    sys_info = health.get("system") or {}
    if health:
        print(
            f"Model / Context:  {BAYMAX_MODEL_DISPLAY} | ctx={health.get('context_tokens')} | "
            f"engine_rss_gb={sys_info.get('engine_rss_gb')}"
        )
    procs = snap.get("processes") or []
    if procs:
        print("Process CPU Affinity & Memory:")
        for pr in procs:
            swap_gib = float(pr.get("swap_gib") or 0.0)
            mem_txt = f"rss={pr['rss_gib']:.2f} GiB" + (f" swap={swap_gib:.2f} GiB" if swap_gib >= 0.01 else "")
            print(f"  [{pr['role']}] pid={pr['pid']} comm={pr['comm']} cpus={pr['cpus_allowed']} {mem_txt}")
            for th in pr.get("threads", [])[:12]:
                print(f"      tid={th['tid']} name={th['name']} cpus={th['cpus_allowed']}")
    return 0


def _cmd_start(profile: ProfileName, host: str, port: int, wait_s: float) -> int:
    res = start_engine(profile_name=profile, host=host, port=port, wait_s=wait_s)
    print(f"{BRAND_NAME} {res['status']} | profile={res['profile']} | url={res['url']} | custom_native={res.get('custom_native')}")
    for w in res.get("warnings") or []:
        print(f"Warning: {w}", file=sys.stderr)
    return 0


def _cmd_stop(port: int) -> int:
    res = stop_engine(port=port)
    print(f"{BRAND_NAME} stopped PIDs: {res['stopped_pids']} | offline={res['offline']}")
    return 0 if res["offline"] else 1


def _cmd_build(clean: bool) -> int:
    res = apply_and_build_native(clean=clean)
    if res.get("ok"):
        print(f"{BRAND_NAME} built custom AVX-VNNI native engine: {res['binary']} (patch={res['patch']})")
        return 0
    print(f"Build failed: {res.get('error', res.get('output_tail', 'unknown error'))}", file=sys.stderr)
    if res.get("install_command"):
        print(f"Run:\n  {res['install_command']}", file=sys.stderr)
    elif res.get("output_tail"):
        print(res["output_tail"], file=sys.stderr)
    return 1


async def _run_bench_async(profile: ProfileName | None, tokens: int, prompt: str) -> dict[str, Any]:
    paths = EnginePaths.discover()
    if profile is not None:
        stop_engine(paths)
        start_engine(profile_name=profile, paths=paths)
    elif probe_health(f"http://{DEFAULT_HOST}:{DEFAULT_PORT}") is None:
        start_engine(profile_name=DEFAULT_PROFILE, paths=paths)

    client = BaymaxClient(f"http://{DEFAULT_HOST}:{DEFAULT_PORT}")
    status = await client.fetch_status()
    model = status.model_id or DEFAULT_MODEL_ID

    messages = [{"role": "user", "content": prompt}]
    t0 = time.perf_counter()
    first_tok_t: float | None = None
    usage: dict[str, int] = {}

    async for ev in client.stream_chat(
        model=model,
        messages=messages,
        thinking_level="low",
        tools=None,
        max_tokens=tokens,
    ):
        if ev.kind in ("reasoning", "content") and first_tok_t is None:
            first_tok_t = time.perf_counter()
        elif ev.kind == "usage":
            usage = ev.usage

    wall_s = time.perf_counter() - t0
    ttft_s = (first_tok_t - t0) if first_tok_t else wall_s
    comp = usage.get("completion_tokens", 0)
    decode_s = max(0.05, wall_s - ttft_s) if first_tok_t and wall_s > ttft_s else wall_s
    status_after = await client.fetch_status()
    snap = engine_status_snapshot(paths=paths)
    return {
        "engine": BRAND_NAME,
        "profile": snap["profile"],
        "custom_native": snap["using_custom_native"],
        "wall_s": round(wall_s, 3),
        "ttft_s": round(ttft_s, 3),
        "completion_tokens": comp,
        "tok_s": round(comp / wall_s, 2) if wall_s > 0 and comp else None,
        "decode_tok_s": round(comp / decode_s, 2) if decode_s > 0 and comp else None,
        "rss_gb": status_after.rss_gb,
        "last_profile": status_after.last_profile,
        "processes": [
            {
                "role": pr["role"],
                "pid": pr["pid"],
                "cpus": pr["cpus_allowed"],
                "rss_gib": round(pr["rss_gib"], 2),
                "threads": pr["threads"][:8],
            }
            for pr in snap["processes"]
        ],
    }


def _cmd_bench(profile: ProfileName | None, tokens: int, prompt: str) -> int:
    topo = discover_topology()
    if topo.e_core_cpus:
        pin_process_to_cpus(topo.e_core_cpus)
    result = asyncio.run(_run_bench_async(profile, tokens, prompt))
    print(json.dumps(result, indent=2))
    return 0


async def run_gate_recalibration(
    *,
    from_cache: bool = False,
    from_logs: bool = False,
    logs_path: Path | None = None,
    out_path: Path | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Recalibrate `baymax_gate.bin` using baseline + telemetry logs (optionally querying live engine)."""
    import os

    store = BaymaxMemoryStore()
    paths = EnginePaths.discover()
    cache_file = paths.root / ".baymax" / "calib_hidden_cache.json"
    target_out = out_path or (paths.model_dir / "baymax_gate.bin")
    effective_logs = logs_path or (store.gate_logs_jsonl if from_logs or store.gate_logs_jsonl.is_file() else None)

    started_here = False
    client: BaymaxClient | None = None

    async def _fetch_hidden(prompt: str, cwd_hint: str) -> list[float] | None:
        nonlocal started_here, client
        if client is None:
            url = f"http://{DEFAULT_HOST}:{DEFAULT_PORT}"
            if probe_health(url) is None:
                prev_mtp = os.environ.get("Q36_MTP")
                prev_ps = os.environ.get("COLI_PREFIX_STORE")
                os.environ["Q36_MTP"] = "0"
                os.environ["COLI_PREFIX_STORE"] = "1"
                try:
                    start_engine(profile_name=DEFAULT_PROFILE, paths=paths, attached=False, wait_s=90.0)
                finally:
                    if prev_mtp is None:
                        os.environ.pop("Q36_MTP", None)
                    else:
                        os.environ["Q36_MTP"] = prev_mtp
                    if prev_ps is None:
                        os.environ.pop("COLI_PREFIX_STORE", None)
                    else:
                        os.environ["COLI_PREFIX_STORE"] = prev_ps
                started_here = True
            client = BaymaxClient(url)
        use_cwd = cwd_hint or str(paths.root)
        msgs = [
            {"role": "system", "content": BAYMAX_SYSTEM_PROMPT},
            {"role": "user", "content": f"[cwd: {use_cwd} | today: 2026-12-15 (Mon)]\n{prompt}"},
        ]
        res = await client.eval_baymax_gate(msgs, tools=TOOL_SCHEMAS, dump_hidden=True)
        if not res or not isinstance(res.get("hidden_f32"), list):
            return None
        return [float(v) for v in res["hidden_f32"]]

    try:
        return await recalibrate_bmhd_from_logs(
            base_rows=DEFAULT_CALIBRATION_ROWS,
            gate_logs_path=effective_logs,
            cache_file=cache_file,
            out_path=target_out,
            head_specs=DEFAULT_HEAD_SPECS,
            hidden_fetcher=None if from_cache else _fetch_hidden,
            from_cache_only=from_cache,
            dry_run=dry_run,
        )
    finally:
        if started_here:
            stop_engine(paths=paths)


def _cmd_gate(args: argparse.Namespace) -> int:
    """Handle `baymax gate [stats|recalibrate]` CLI subcommands."""
    store = BaymaxMemoryStore()
    if args.action == "stats":
        st = store.gate_stats()
        print(json.dumps(st, indent=2, ensure_ascii=False))
        return 0

    summary = asyncio.run(
        run_gate_recalibration(
            from_cache=bool(args.from_cache),
            from_logs=bool(args.from_logs),
            logs_path=args.logs,
            out_path=args.out,
            dry_run=bool(args.dry_run),
        )
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


def _cmd_model(action: str, target: str | None, keep_old: bool, *, pack: bool = False) -> int:
    if action == "status":
        snap = model_status_snapshot()
        print(f"Active model:     {BAYMAX_MODEL_DISPLAY}")
        print(f"Installed packs:  {len(snap['installed_models'])}")
        got_gb = snap["download_bytes"] / (1024**3)
        tot_gb = snap["download_total_bytes"] / (1024**3)
        print(f"{BAYMAX_MODEL_DISPLAY}:  {got_gb:.2f} / {tot_gb:.2f} GiB ({snap['download_pct']:.1f}%) | imported={snap['imported']} packed={snap['packed']}")
        for idx, f in enumerate(snap["download_files"], 1):
            print(f"  - {BAYMAX_MODEL_DISPLAY} shard {idx}: {f['bytes'] / (1024**2):.1f} / {f['expected_bytes'] / (1024**2):.1f} MiB")
        if snap["download_pct"] < 100.0:
            print("\nDownload active; run `baymax model install [--pack]` once finished to import.")
        return 0
    if action == "use":
        if not target:
            print("Usage: baymax model use <model_dir_name>", file=sys.stderr)
            return 1
        chosen = set_active_model(target)
        print(f"{BRAND_NAME} active model -> {chosen}")
        return 0
    if action == "install":
        from .engine import install_baymax_model
        res = install_baymax_model(pack_experts=pack)
        print(json.dumps(res, indent=2))
        return 0
    return 1


_JARVIS_SUBCOMMANDS = ("start", "stop", "status", "bench", "download")
_JARVIS_VALUE_FLAGS = {"--tier", "--port", "--tokens", "--prompt", "--thinking", "--mode", "--cwd", "--idle-sleep"}


def _add_jarvis_tier_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--tier", choices=tuple(JARVIS_MODELS), default=DEFAULT_JARVIS_TIER, help="Jarvis tier: 2b (fast default) or 4b (sharper)")
    parser.add_argument("--4b", dest="use_4b", action="store_true", help="Shortcut for --tier 4b")
    parser.add_argument("--port", type=int, default=DEFAULT_JARVIS_PORT)
    parser.add_argument("--idle-sleep", type=int, default=300, help="Seconds before llama-server unloads model when idle (0 disables)")


def build_jarvis_subcommand_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="jarvis", description="Manage the fast Jarvis 2B/4B sidekick server")
    sub = parser.add_subparsers(dest="subcommand", required=True)

    p_start = sub.add_parser("start", help="Start Jarvis llama-server on P-cores")
    _add_jarvis_tier_flags(p_start)
    p_start.add_argument("--wait", type=float, default=30.0)

    p_stop = sub.add_parser("stop", help="Stop Jarvis llama-server")
    p_stop.add_argument("--port", type=int, default=DEFAULT_JARVIS_PORT)

    p_status = sub.add_parser("status", help="Show Jarvis status, installed tiers, PID, RSS, and CPU affinity")
    p_status.add_argument("--port", type=int, default=DEFAULT_JARVIS_PORT)
    p_status.add_argument("--json", action="store_true")

    p_dl = sub.add_parser("download", help="Download Jarvis 2B or 4B GGUF + vision mmproj")
    _add_jarvis_tier_flags(p_dl)

    p_bench = sub.add_parser("bench", help="Benchmark Jarvis TTFT and decode tok/s live")
    _add_jarvis_tier_flags(p_bench)
    p_bench.add_argument("--tokens", type=int, default=96)
    p_bench.add_argument("--prompt", default="Give a concise 3-bullet overview of how CPU KV caching helps local LLMs.")

    return parser


def build_jarvis_chat_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="jarvis",
        description="Divi ♥ Jarvis — fast abliterated 2B/4B sidekick with screen vision (subcommands: start, stop, status, bench, download)",
    )
    _add_jarvis_tier_flags(parser)
    parser.add_argument("--screen", action="store_true", help="Capture current screen via Spectacle and analyze immediately")
    parser.add_argument("--thinking", choices=APP_THINKING_MODES, default="off", help="Default thinking mode (default: off for max speed)")
    parser.add_argument("--mode", choices=[m.value for m in PermissionMode], default=PermissionMode.AUTO_READ.value)
    parser.add_argument("--cwd", default=".", help="Workspace path")
    parser.add_argument("prompt", nargs="*", help="Optional initial question to ask immediately")
    return parser


def _selected_jarvis_tier(args: argparse.Namespace) -> JarvisTier:
    return "4b" if getattr(args, "use_4b", False) else args.tier


def _first_jarvis_positional(tokens: list[str]) -> str | None:
    skip_next = False
    for tok in tokens:
        if skip_next:
            skip_next = False
            continue
        if tok == "--":
            break
        if tok.startswith("-"):
            if "=" not in tok and tok in _JARVIS_VALUE_FLAGS:
                skip_next = True
            continue
        return tok
    return None


def _cmd_jarvis_status(port: int, as_json: bool) -> int:
    snap = jarvis_status_snapshot(port=port)
    if as_json:
        print(json.dumps(snap, indent=2))
        return 0
    installed = ", ".join(t for t, ok in snap["installed_tiers"].items() if ok) or "none"
    print(f"Engine:           {BRAND_NAME} Jarvis ({snap['url']})")
    print(f"Status:           {'online' if snap['online'] else 'offline'}")
    print(f"Active tier:      {snap['tier']} ({snap['alias']})")
    print(f"Installed tiers:  {installed}")
    proc = snap.get("process")
    if proc:
        print(f"Process / RSS:    pid={proc['pid']} | rss={proc['rss_gib']:.2f} GiB | cpus={proc['cpus']}")
    return 0


async def _run_jarvis_bench_async(tier: JarvisTier, port: int, tokens: int, prompt: str, idle_sleep_s: int) -> dict[str, Any]:
    paths = EnginePaths.discover()
    spec = resolve_jarvis_spec(tier)
    download_jarvis_model(spec.tier, paths=paths)
    start_jarvis_server(tier=spec.tier, paths=paths, port=port, idle_sleep_s=idle_sleep_s)
    base_url = f"http://{DEFAULT_JARVIS_HOST}:{port}"
    client = BaymaxClient(base_url=base_url)

    t0 = time.perf_counter()
    first_tok_t: float | None = None
    answer = ""
    usage: dict[str, Any] = {}
    async for ev in client.stream_chat(
        model=spec.alias,
        messages=[{"role": "user", "content": prompt}],
        thinking_level="off",
        tools=None,
        max_tokens=tokens,
    ):
        if ev.kind in ("reasoning", "content") and first_tok_t is None:
            first_tok_t = time.perf_counter()
        if ev.kind == "content":
            answer += ev.text
        elif ev.kind == "usage":
            usage = ev.usage

    wall_s = time.perf_counter() - t0
    ttft_s = (first_tok_t - t0) if first_tok_t is not None else wall_s
    decode_s = max(0.05, wall_s - ttft_s) if first_tok_t is not None else wall_s
    comp_toks = int(usage.get("completion_tokens") or max(1, len(answer.split())))
    prompt_toks = usage.get("prompt_tokens")
    snap = jarvis_status_snapshot(paths=paths, port=port)
    proc = snap.get("process") or {}
    return {
        "tier": spec.tier,
        "alias": spec.alias,
        "wall_s": round(wall_s, 3),
        "ttft_s": round(ttft_s, 3),
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
        "overall_tok_s": round(comp_toks / max(0.05, wall_s), 2),
        "decode_tok_s": round(comp_toks / decode_s, 2),
        "rss_gib": proc.get("rss_gib"),
        "cpus": proc.get("cpus"),
    }


def _cmd_jarvis_chat(args: argparse.Namespace) -> int:
    from rich.console import Console

    paths = EnginePaths.discover()
    topo = discover_topology()
    if topo.e_core_cpus:
        pin_process_to_cpus(topo.e_core_cpus)

    tier = _selected_jarvis_tier(args)
    spec = resolve_jarvis_spec(tier)
    console = Console(theme=DIVI_RICH_THEME)

    model_path = paths.root / "models" / spec.model_rel
    if not model_path.is_file():
        console.print(f"[{ACCENT_HEX}]Downloading Jarvis {spec.tier} ({spec.summary})...[/]")
        download_jarvis_model(spec.tier, paths=paths, console=console)

    base_url = f"http://{DEFAULT_JARVIS_HOST}:{args.port}"
    status_now = jarvis_status_snapshot(paths=paths, port=args.port)
    if not status_now["online"] or status_now.get("tier") != spec.tier:
        console.print(f"[{ACCENT_HEX}]Starting Jarvis ({spec.tier}) on P-cores...[/]")
        start_jarvis_server(
            tier=spec.tier,
            paths=paths,
            topology=topo,
            port=args.port,
            idle_sleep_s=args.idle_sleep,
        )

    initial_prompt: dict[str, Any] | None = None
    prompt_text = " ".join(args.prompt).strip()
    if args.screen:
        shot = capture_screenshot()
        data_url = encode_image_data_url(shot)
        question = prompt_text or "Describe what is currently on my screen and help with any error or issue you see."
        console.print(f"[{ACCENT_HEX}]Captured {shot.name} — opening Jarvis ({spec.tier})...[/]")
        initial_prompt = {
            "role": "user",
            "content": [
                {"type": "text", "text": question},
                {"type": "image_url", "image_url": {"url": data_url}},
            ],
        }
    elif prompt_text:
        initial_prompt = {"role": "user", "content": prompt_text}

    app = BaymaxTerminalApp(
        base_url=base_url,
        model=spec.alias,
        cwd=Path(args.cwd).resolve(),
        thinking=args.thinking,
        mode=PermissionMode(args.mode),
        engine_paths=paths,
        console=console,
        engine_kind="jarvis",
        jarvis_tier=spec.tier,
        initial_prompt=initial_prompt,
    )
    asyncio.run(app.run())
    return 0


def jarvis_main(argv: list[str] | None = None) -> int:
    tokens = list(sys.argv[1:]) if argv is None else list(argv)
    if _first_jarvis_positional(tokens) in _JARVIS_SUBCOMMANDS:
        args = build_jarvis_subcommand_parser().parse_args(tokens)
        sub = args.subcommand
        if sub == "status":
            return _cmd_jarvis_status(args.port, args.json)
        if sub == "stop":
            res = stop_jarvis_server(port=args.port)
            print(f"Jarvis stopped PIDs: {res['stopped_pids']} | offline={res['offline']}")
            return 0 if res["offline"] else 1
        tier = _selected_jarvis_tier(args)
        if sub == "download":
            from rich.console import Console
            out = download_jarvis_model(tier, console=Console(theme=DIVI_RICH_THEME))
            print(f"Jarvis {tier} ready: {out['model']} (vision: {out['mmproj']})")
            return 0
        if sub == "start":
            paths = EnginePaths.discover()
            spec = resolve_jarvis_spec(tier)
            if not (paths.root / "models" / spec.model_rel).is_file():
                from rich.console import Console
                download_jarvis_model(spec.tier, paths=paths, console=Console(theme=DIVI_RICH_THEME))
            res = start_jarvis_server(tier=spec.tier, paths=paths, port=args.port, idle_sleep_s=args.idle_sleep, wait_s=args.wait)
            print(f"Jarvis {res['status']} | tier={res['tier']} | alias={res['alias']} | url={res['url']}")
            return 0
        if sub == "bench":
            res = asyncio.run(_run_jarvis_bench_async(tier, args.port, args.tokens, args.prompt, args.idle_sleep))
            print(json.dumps(res, indent=2))
            return 0

    args = build_jarvis_chat_parser().parse_args(tokens)
    return _cmd_jarvis_chat(args)


def main(argv: list[str] | None = None) -> int:
    raw_args = list(sys.argv[1:]) if argv is None else list(argv)
    if raw_args and raw_args[0] == "jarvis":
        return jarvis_main(raw_args[1:])
    parser = build_parser()
    args = parser.parse_args(raw_args)

    cmd = args.command or "chat"
    if cmd == "hardware":
        return _cmd_hardware(args.json)
    if cmd == "status":
        return _cmd_status(args.port, args.json)
    if cmd == "start":
        return _cmd_start(args.profile, args.host, args.port, args.wait)
    if cmd == "stop":
        return _cmd_stop(args.port)
    if cmd == "build":
        return _cmd_build(args.clean)
    if cmd == "bench":
        return _cmd_bench(args.profile, args.tokens, args.prompt)
    if cmd == "model":
        return _cmd_model(args.action, args.target, args.keep_old, pack=bool(getattr(args, "pack", False)))
    if cmd == "eval":
        report = asyncio.run(
            run_live_eval_cli(
                suite=args.suite,
                profile=args.profile,
                ab_lookup=bool(args.ab_lookup),
                out_path=args.out,
            )
        )
        if args.json:
            print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
        else:
            print(f"[Baymax eval] suite={report.suite} passed={report.passed}/{report.total} rss_peak={report.rss_peak_gb} GiB")
            for r in report.results:
                mark = "PASS" if r.passed else "FAIL"
                print(f"  [{mark}] {r.id} ({r.mode}): {r.wall_s:.2f}s | ttft={r.ttft_s:.2f}s | tok/s={r.decode_tok_s} | {r.detail}")
            if report.saved_path:
                print(f"Saved report -> {report.saved_path}")
        return 0 if report.passed == report.total else 1
    if cmd == "gate":
        return _cmd_gate(args)
    if cmd == "gui":
        import os
        import subprocess

        repo_root = Path(__file__).resolve().parents[2]
        sys_py = "/usr/bin/python3" if Path("/usr/bin/python3").is_file() else sys.executable
        env = dict(os.environ)
        src_dir = str(repo_root / "src")
        old_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{src_dir}:{old_pp}" if old_pp else src_dir
        gui_argv = [
            sys_py,
            "-m",
            "local_ai.gui_app",
            "--url",
            args.url,
            "--api-key",
            args.api_key,
            "--cwd",
            str(Path(args.cwd).resolve()),
            "--thinking",
            args.thinking,
            "--mode",
            args.mode,
            "--profile",
            args.profile,
        ]
        if args.model:
            gui_argv.extend(["--model", args.model])
        if getattr(args, "project", None):
            gui_argv.extend(["--project", str(args.project)])
        if getattr(args, "scratch", False):
            gui_argv.append("--scratch")
        if getattr(args, "all_chat", False):
            gui_argv.append("--all-chat")
        if getattr(args, "no_auto_start", False):
            gui_argv.append("--no-auto-start")
        if getattr(args, "keep_daemon", False):
            gui_argv.append("--keep-daemon")
        return subprocess.call(gui_argv, env=env, cwd=str(repo_root))

    if cmd == "setup":
        from rich.console import Console

        con = Console(theme=DIVI_RICH_THEME)
        if getattr(args, "status", False):
            hw = detect_host_hardware()
            ests = estimate_model_speeds(hw)
            render_hardware_and_speed_table(hw, ests, con)
            return 0
        mem_setup = BaymaxMemoryStore()
        run_onboarding_wizard(mem_setup.root, console=con)
        return 0

    if cmd == "desktop":
        chosen_key = "copilot" if getattr(args, "copilot", False) else args.shortcut
        res = install_desktop_entry(shortcut=chosen_key, gui=bool(getattr(args, "gui", False)))
        if args.json:
            print(json.dumps(res, indent=2))
        else:
            print(f"{BRAND_NAME} desktop entry -> {res['desktop_path']}")
            print(f"Exec: {res['exec']}")
            if res.get("shortcut"):
                print(f"KDE shortcut: {res['shortcut']} ({res.get('shortcut_config')})")
            else:
                print("Tip: bind a KDE global shortcut anytime via `baymax desktop --shortcut Meta+B`")
        return 0

    import os
    import signal

    topo = discover_topology()
    if topo.e_core_cpus:
        pin_process_to_cpus(topo.e_core_cpus)

    from .memory import BaymaxMemoryStore
    mem = BaymaxMemoryStore()
    profile = load_user_profile(mem.root)
    if not profile.onboarded and sys.stdin.isatty() and sys.stdout.isatty() and not getattr(args, "no_setup", False):
        from rich.console import Console

        profile = run_onboarding_wizard(mem.root, console=Console(theme=DIVI_RICH_THEME))
    if profile.onboarded:
        if args.url.rstrip("/") == f"http://{DEFAULT_HOST}:{DEFAULT_PORT}" and profile.api_base_url:
            args.url = profile.api_base_url.rstrip("/")
        if args.profile == DEFAULT_PROFILE and profile.ram_profile in PROFILES:
            args.profile = profile.ram_profile
        if not args.model and profile.model_id:
            args.model = profile.model_id
        if args.mode == "ask" and profile.permission_mode in ("ask", "auto-edit", "yolo"):
            args.mode = profile.permission_mode

    is_default_local = args.url.rstrip("/") == f"http://{DEFAULT_HOST}:{DEFAULT_PORT}"
    auto_started = False
    if not args.no_auto_start and is_default_local and probe_health(args.url, timeout_s=1.0) is None:
        from rich.console import Console
        con = Console(theme=DIVI_RICH_THEME)
        con.print(f"[brand]{BRAND_NAME}[/] starting local engine (`{args.profile}`) inside terminal session...")
        try:
            res = start_engine(
                profile_name=args.profile,
                attached=not args.keep_daemon,
                parent_pid=os.getpid(),
                model_path=(profile.local_model_path or None),
                model_id=(args.model or profile.model_id or BAYMAX_DEFAULT_MODEL_ID),
            )
            auto_started = True
            for w in res.get("warnings") or []:
                con.print(f"[warn]Warning:[/] {w}")
        except (FileNotFoundError, RuntimeError) as exc:
            con.print(f"[warn]Local engine unavailable:[/] {exc}")
            con.print("[muted]Tip: run `baymax setup` or `/setup` to download a model or connect an OpenAI-compatible endpoint.[/]")

    cleaned_up = False

    def _cleanup_on_exit() -> None:
        nonlocal cleaned_up
        if cleaned_up:
            return
        cleaned_up = True
        if not args.keep_daemon and is_default_local:
            stop_engine(port=DEFAULT_PORT)

    prev_hup = signal.getsignal(signal.SIGHUP) if hasattr(signal, "SIGHUP") else None
    prev_term = signal.getsignal(signal.SIGTERM) if hasattr(signal, "SIGTERM") else None
    if hasattr(signal, "SIGHUP"):
        signal.signal(signal.SIGHUP, lambda *_: (_cleanup_on_exit(), sys.exit(0)))
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, lambda *_: (_cleanup_on_exit(), sys.exit(0)))

    from .workspaces import (
        create_scratch_workspace,
        detect_workspace_mode,
        open_project_workspace,
        system_workspace,
    )
    if getattr(args, "all_chat", False):
        ws = system_workspace(mem.root)
    elif getattr(args, "scratch", False):
        ws = create_scratch_workspace(mem.root)
    elif getattr(args, "project", None):
        ws = open_project_workspace(mem.root, Path(args.project))
    else:
        ws = detect_workspace_mode(mem.root, Path(args.cwd))
    if ws.mode in ("project", "scratch") and (getattr(args, "project", None) or getattr(args, "scratch", False)):
        try:
            mem.kb.index_path(ws.path, source_kind="workspace")
        except Exception:
            pass

    use_full_tui = bool(args.full_tui) and not args.inline and sys.stdin.isatty() and sys.stdout.isatty()
    try:
        if use_full_tui:
            from .tui import BaymaxFullTUI

            full_app = BaymaxFullTUI(
                base_url=args.url,
                api_key=args.api_key,
                model=args.model,
                cwd=ws.path,
                thinking=args.thinking,
                mode=PermissionMode(args.mode),
                profile=args.profile,
            )
            full_app.run()
        else:
            app = BaymaxTerminalApp(
                base_url=args.url,
                api_key=args.api_key,
                model=args.model,
                cwd=ws.path,
                thinking=args.thinking,
                mode=PermissionMode(args.mode),
                profile=args.profile,
                memory_store=mem,
                workspace_state=ws,
            )
            asyncio.run(app.run())
    finally:
        _cleanup_on_exit()
        if prev_hup is not None and hasattr(signal, "SIGHUP"):
            signal.signal(signal.SIGHUP, prev_hup)
        if prev_term is not None and hasattr(signal, "SIGTERM"):
            signal.signal(signal.SIGTERM, prev_term)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
