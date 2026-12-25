"""Load-efficient runtime governor, context pruner, serialized inference lock, and ephemeral workload runner."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import signal
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class SystemLoadSnapshot:
    """Instant host memory and CPU load snapshot from `/proc`."""

    mem_total_gib: float
    mem_available_gib: float
    swap_free_gib: float
    load_1m: float
    cpu_count: int
    pressure: str  # "normal" | "tight" | "critical"


@dataclass(frozen=True)
class LoadBudget:
    """Adaptive inference and context budgets derived from live host pressure."""

    pressure: str
    max_context_chars: int
    keep_recent_tools: int
    max_thinking: str
    default_max_tokens: int | None


@dataclass
class InferenceStats:
    """Rolling inference throughput and memory compaction telemetry for `/load`."""

    calls: int = 0
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    ttft_samples: list[float] = field(default_factory=list)
    decode_samples: list[float] = field(default_factory=list)
    compactions: int = 0
    pruned_tool_msgs: int = 0

    def record(
        self,
        *,
        prompt_tokens: int | None = None,
        completion_tokens: int | None = None,
        ttft_s: float | None = None,
        decode_tok_s: float | None = None,
    ) -> None:
        self.calls += 1
        if isinstance(prompt_tokens, int) and prompt_tokens > 0:
            self.total_prompt_tokens += prompt_tokens
        if isinstance(completion_tokens, int) and completion_tokens > 0:
            self.total_completion_tokens += completion_tokens
        if isinstance(ttft_s, (int, float)) and ttft_s >= 0:
            self.ttft_samples.append(float(ttft_s))
            if len(self.ttft_samples) > 40:
                del self.ttft_samples[:-40]
        if isinstance(decode_tok_s, (int, float)) and decode_tok_s > 0:
            self.decode_samples.append(float(decode_tok_s))
            if len(self.decode_samples) > 40:
                del self.decode_samples[:-40]

    def summary(self) -> dict[str, Any]:
        return {
            "calls": self.calls,
            "total_prompt_tokens": self.total_prompt_tokens,
            "total_completion_tokens": self.total_completion_tokens,
            "avg_ttft_s": round(sum(self.ttft_samples) / len(self.ttft_samples), 2) if self.ttft_samples else None,
            "avg_decode_tok_s": round(sum(self.decode_samples) / len(self.decode_samples), 1)
            if self.decode_samples
            else None,
            "compactions": self.compactions,
            "pruned_tool_msgs": self.pruned_tool_msgs,
        }


def sample_system_load() -> SystemLoadSnapshot:
    """Read `/proc/meminfo` and `os.getloadavg()` in <0.2ms with zero external dependencies."""
    mem_total_kb = 0
    mem_avail_kb = 0
    swap_free_kb = 0
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("MemTotal:"):
                mem_total_kb = int(line.split()[1])
            elif line.startswith("MemAvailable:"):
                mem_avail_kb = int(line.split()[1])
            elif line.startswith("SwapFree:"):
                swap_free_kb = int(line.split()[1])
    except (OSError, ValueError, IndexError):
        pass

    try:
        load_1m = float(os.getloadavg()[0])
    except OSError:
        load_1m = 0.0

    cpu_count = os.cpu_count() or 1
    mem_avail_gib = mem_avail_kb / (1024.0 * 1024.0)
    mem_total_gib = mem_total_kb / (1024.0 * 1024.0)
    swap_free_gib = swap_free_kb / (1024.0 * 1024.0)

    if mem_total_kb > 0 and mem_avail_gib < 0.45:
        pressure = "critical"
    elif (mem_total_kb > 0 and mem_avail_gib < 0.90) or load_1m > max(6.0, cpu_count * 1.25):
        pressure = "tight"
    else:
        pressure = "normal"

    return SystemLoadSnapshot(
        mem_total_gib=round(mem_total_gib, 2),
        mem_available_gib=round(mem_avail_gib, 2),
        swap_free_gib=round(swap_free_gib, 2),
        load_1m=round(load_1m, 2),
        cpu_count=cpu_count,
        pressure=pressure,
    )


class LoadGovernor:
    """Adaptive inference scheduler + memory/context budgeter for single-slot DeltaNet engines."""

    def __init__(self) -> None:
        self.inference_lock = asyncio.Lock()
        self.stats = InferenceStats()

    def current_budget(self, snapshot: SystemLoadSnapshot | None = None) -> LoadBudget:
        snap = snapshot or sample_system_load()
        if snap.pressure == "critical":
            return LoadBudget(
                pressure="critical",
                max_context_chars=24_000,
                keep_recent_tools=2,
                max_thinking="off",
                default_max_tokens=1400,
            )
        if snap.pressure == "tight":
            return LoadBudget(
                pressure="tight",
                max_context_chars=54_000,
                keep_recent_tools=2,
                max_thinking="low",
                default_max_tokens=3400,
            )
        return LoadBudget(
            pressure="normal",
            max_context_chars=160_000,
            keep_recent_tools=4,
            max_thinking="xhigh",
            default_max_tokens=None,
        )

    @staticmethod
    def clamp_thinking(effort: str, budget: LoadBudget) -> str:
        order = ("off", "low", "medium", "high", "xhigh")
        if effort not in order or budget.max_thinking not in order:
            return effort
        if order.index(effort) > order.index(budget.max_thinking):
            return budget.max_thinking
        return effort


def prune_stale_tool_outputs(
    messages: list[dict[str, Any]],
    *,
    keep_last_tools: int = 3,
    min_chars_to_prune: int = 600,
) -> tuple[list[dict[str, Any]], int]:
    """Shrink bulky older `role='tool'` blobs into compact 1-line summaries while preserving turn structure."""
    tool_indices = [
        idx
        for idx, m in enumerate(messages)
        if m.get("role") == "tool" and len(str(m.get("content") or "")) >= min_chars_to_prune
    ]
    if len(tool_indices) <= keep_last_tools:
        return messages, 0

    to_shrink = set(tool_indices[:-keep_last_tools] if keep_last_tools > 0 else tool_indices)
    pruned_count = 0
    out: list[dict[str, Any]] = []
    for idx, m in enumerate(messages):
        if idx in to_shrink:
            raw = str(m.get("content") or "")
            first_ln = " ".join(raw.splitlines()[:2]).strip()
            if len(first_ln) > 120:
                first_ln = first_ln[:117] + "..."
            name = str(m.get("name") or "tool")
            nm = dict(m)
            nm["content"] = f"[pruned {name}: {len(raw)} chars | summary: {first_ln}]"
            out.append(nm)
            pruned_count += 1
        else:
            out.append(m)
    return out, pruned_count


def build_sandboxed_argv(cmd: str, cwd: Path, *, sandbox_mode: str = "off") -> tuple[list[str], bool]:
    """Return `(argv, used_bwrap)` wrapping `bash -lc cmd` in Bubblewrap when requested."""
    if sandbox_mode in ("workspace", "strict"):
        bwrap_bin = shutil.which("bwrap")
        if bwrap_bin and cwd.is_dir():
            argv = [
                bwrap_bin,
                "--ro-bind",
                "/",
                "/",
                "--dev",
                "/dev",
                "--proc",
                "/proc",
                "--tmpfs",
                "/tmp",
                "--bind",
                str(cwd.resolve()),
                str(cwd.resolve()),
                "--chdir",
                str(cwd.resolve()),
                "--die-with-parent",
            ]
            if sandbox_mode == "strict":
                argv.append("--unshare-net")
            argv.extend(["--", "bash", "-lc", cmd])
            return argv, True
    return ["bash", "-lc", cmd], False


async def run_system_workload(
    command: str,
    cwd: Path,
    *,
    ready_url: str = "",
    probe_commands: list[str] | None = None,
    startup_timeout_s: float = 12.0,
    run_timeout_s: float = 25.0,
    sandbox_mode: str = "off",
) -> dict[str, Any]:
    """Launch a system workload or server in an isolated process group, probe readiness/assertions, and clean up all PIDs."""
    cmd = (command or "").strip()
    if not cmd:
        return {"ok": False, "error": "command is required"}

    start_t = time.perf_counter()
    argv, _used_bwrap = build_sandboxed_argv(cmd, cwd, sandbox_mode=sandbox_mode)
    proc = await asyncio.create_subprocess_exec(
        *argv,
        cwd=str(cwd),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        start_new_session=True,
    )
    pgid = proc.pid

    async def _terminate_group() -> None:
        if proc.returncode is not None:
            return
        try:
            os.killpg(pgid, signal.SIGTERM)
        except ProcessLookupError:
            return
        try:
            await asyncio.wait_for(proc.wait(), timeout=2.5)
        except TimeoutError:
            try:
                os.killpg(pgid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            try:
                await asyncio.wait_for(proc.wait(), timeout=2.0)
            except TimeoutError:
                pass

    probe_results: list[dict[str, Any]] = []
    ready_ok = not ready_url.strip()
    ready_status: int | None = None
    ready_body = ""
    early_exit: int | None = None

    try:
        if ready_url.strip():
            deadline = time.perf_counter() + max(1.0, min(45.0, startup_timeout_s))
            while time.perf_counter() < deadline:
                if proc.returncode is not None:
                    early_exit = proc.returncode
                    break
                try:
                    def _poll_http() -> tuple[int, str]:
                        req = urllib.request.Request(ready_url.strip(), method="GET")
                        with urllib.request.urlopen(req, timeout=1.5) as resp:
                            return int(resp.status), resp.read(512).decode("utf-8", errors="replace")

                    status, body = await asyncio.to_thread(_poll_http)
                    ready_status = status
                    ready_body = body.strip()
                    if status < 500:
                        ready_ok = True
                        break
                except (urllib.error.URLError, TimeoutError, OSError):
                    await asyncio.sleep(0.25)

        if ready_ok and early_exit is None and probe_commands:
            for p_cmd in probe_commands[:5]:
                p_str = (p_cmd or "").strip()
                if not p_str:
                    continue
                p_proc = await asyncio.create_subprocess_exec(
                    "bash",
                    "-lc",
                    p_str,
                    cwd=str(cwd),
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                    start_new_session=True,
                )
                try:
                    p_out, p_err = await asyncio.wait_for(
                        p_proc.communicate(),
                        timeout=max(2.0, min(30.0, run_timeout_s)),
                    )
                    probe_results.append(
                        {
                            "command": p_str,
                            "ok": p_proc.returncode == 0,
                            "exit_code": p_proc.returncode,
                            "output": (p_out.decode("utf-8", errors="replace") + "\n" + p_err.decode("utf-8", errors="replace")).strip()[-600:],
                        }
                    )
                except TimeoutError:
                    try:
                        os.killpg(p_proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    await p_proc.communicate()
                    probe_results.append({"command": p_str, "ok": False, "exit_code": -1, "output": "Timed out"})
        elif not ready_url.strip() and not probe_commands:
            # Foreground command mode: wait cleanly up to run_timeout_s for exit.
            try:
                await asyncio.wait_for(proc.wait(), timeout=max(1.0, min(60.0, run_timeout_s)))
            except TimeoutError:
                pass
    finally:
        await _terminate_group()

    stdout_b, stderr_b = await proc.communicate()
    stdout_tail = "\n".join(stdout_b.decode("utf-8", errors="replace").splitlines()[-35:]).strip()
    stderr_tail = "\n".join(stderr_b.decode("utf-8", errors="replace").splitlines()[-35:]).strip()

    if ready_url.strip():
        overall_ok = ready_ok and all(p["ok"] for p in probe_results)
    elif probe_commands:
        overall_ok = all(p["ok"] for p in probe_results) and (early_exit in (None, 0))
    else:
        overall_ok = proc.returncode == 0

    return {
        "ok": overall_ok,
        "command": cmd,
        "exit_code": proc.returncode,
        "ready_url": ready_url.strip() or None,
        "ready_ok": ready_ok,
        "ready_status": ready_status,
        "ready_preview": ready_body[:220] if ready_body else None,
        "probes": probe_results,
        "stdout_tail": stdout_tail,
        "stderr_tail": stderr_tail,
        "elapsed_s": round(time.perf_counter() - start_t, 2),
    }
