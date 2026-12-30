"""Unified baymax_engine lifecycle, RAM/speed profiles, P/E affinity, and native C builds."""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

from .hardware import HardwareTopology, discover_topology, pin_process_to_cpus

ProfileName = Literal["lean", "balanced", "max", "baymax"]

BAYMAX_HARD_RAM_CAP_GIB = 13.0
BAYMAX_MIN_OS_HEADROOM_GIB = 0.8
BAYMAX_SHRINK_THRESHOLD_GIB = 13.3


@dataclass(frozen=True)
class EngineProfile:
    """Memory, context, and speculative decoding profile for baymax v_1_35b inference."""

    name: ProfileName
    ctx: int
    cap: int | None
    mtp_drafts: int
    prefix_store: bool
    prefix_disk: bool
    summary: str


PROFILES: dict[ProfileName, EngineProfile] = {
    "lean": EngineProfile(
        name="lean",
        ctx=8192,
        cap=20,
        mtp_drafts=2,
        prefix_store=False,
        prefix_disk=True,
        summary="~5.5-6.0 GiB target | 8k ctx | 20 slots/layer | lighter multitasking footprint",
    ),
    "balanced": EngineProfile(
        name="balanced",
        ctx=16384,
        cap=48,
        mtp_drafts=3,
        prefix_store=True,
        prefix_disk=True,
        summary="~7.0-7.5 GiB target | 16k ctx | 48 slots/layer | 3-draft MTP + prefix cache",
    ),
    "max": EngineProfile(
        name="max",
        ctx=16384,
        cap=None,
        mtp_drafts=3,
        prefix_store=True,
        prefix_disk=True,
        summary="~8.5 GiB target | 16k ctx | auto-tier max cache | peak warm decode speed",
    ),
}

DEFAULT_PROFILE: ProfileName = "balanced"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8000
BAYMAX_MODEL_DISPLAY = "baymax v_1_35b"
BAYMAX_ENGINE_DISPLAY = "baymax_engine"
DEFAULT_MODEL_ID = "baymax_v1_35b"

SC117_BASE_URL = "https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-UD-GGUF/resolve/main"
SC117_FILES: tuple[tuple[str, str, str, int], ...] = (
    (
        "mmproj-BF16.gguf",
        "mmproj-BF16.gguf",
        "db3ccef727493272bd338ca87a3e186caaf5fe442118de1c561f7e07ac15a70e",
        902_822_144,
    ),
    (
        "UD-Q2_K_XL/Qwen4-35B-A3B-abliterated-UD-Q2_K_XL-00002-of-00002.gguf",
        "Qwen4-35B-A3B-abliterated-UD-Q2_K_XL-00002-of-00002.gguf",
        "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4",
        11_520_258_240,
    ),
    (
        "UD-Q2_K_XL/Qwen4-35B-A3B-abliterated-UD-Q2_K_XL-00001-of-00002.gguf",
        "Qwen4-35B-A3B-abliterated-UD-Q2_K_XL-00001-of-00002.gguf",
        "d0ddbf1635bbb9fc23172aeb1d9782d3634bab620a6869268a13f3fe01218339",
        16_161_538_144,
    ),
)


@dataclass(frozen=True)
class EnginePaths:
    """Resolved workspace, runtime, model, and state file paths."""

    root: Path
    model_dir: Path
    colibri_c_dir: Path
    native_launcher: Path
    native_engine: Path
    fallback_launcher: Path
    fallback_engine: Path
    patch_file: Path
    state_dir: Path
    serve_log: Path
    pid_file: Path
    state_file: Path

    @classmethod
    def discover(cls, root: Path | None = None) -> "EnginePaths":
        resolved_root = (
            Path(os.environ["LOCAL_AI_ROOT"]).expanduser().resolve()
            if root is None and os.environ.get("LOCAL_AI_ROOT")
            else (root or Path(__file__).resolve().parents[2]).resolve()
        )
        models_dir = resolved_root / "models"
        active_marker = models_dir / "active.txt"
        default_baymax = models_dir / "qwen36-35b-heretic"
        if os.environ.get("LOCAL_AI_MODEL_DIR"):
            model_dir = Path(os.environ["LOCAL_AI_MODEL_DIR"]).expanduser().resolve()
        elif active_marker.is_file():
            chosen = active_marker.read_text(encoding="utf-8").strip()
            candidate = (models_dir / chosen).resolve() if chosen and not Path(chosen).is_absolute() else Path(chosen)
            model_dir = candidate if candidate.is_dir() else default_baymax
        else:
            model_dir = default_baymax
        colibri_c = resolved_root / "colibri" / "c"
        fallback_dir = Path.home() / ".local" / "share" / "colibri" / "runtime" / "colibri-v2.4.0"
        state_dir = resolved_root / ".run"
        return cls(
            root=resolved_root,
            model_dir=model_dir,
            colibri_c_dir=colibri_c,
            native_launcher=colibri_c / "coli",
            native_engine=colibri_c / "qwen36",
            fallback_launcher=fallback_dir / "coli",
            fallback_engine=fallback_dir / "qwen36",
            patch_file=resolved_root / "native" / "baymax_qwen36.patch",
            state_dir=state_dir,
            serve_log=state_dir / "serve.log",
            pid_file=state_dir / "gateway.pid",
            state_file=state_dir / "engine_state.json",
        )


BAYMAX_MODEL_URL = (
    "https://huggingface.co/llmfan46/Qwen3.6-35B-A3B-uncensored-heretic-Native-MTP-Preserved-GGUF/"
    "resolve/main/Qwen3.6-35B-A3B-uncensored-heretic-Native-MTP-Preserved-Q4_K_M.gguf"
)
BAYMAX_MODEL_FILE = "Qwen3.6-35B-A3B-uncensored-heretic-Native-MTP-Preserved-Q4_K_M.gguf"
BAYMAX_MODEL_BYTES = 21_780_313_248
BAYMAX_DEFAULT_PROFILE = "baymax"
BAYMAX_DEFAULT_MODEL_ID = "baymax_v1_35b"
DEFAULT_PROFILE = BAYMAX_DEFAULT_PROFILE  # type: ignore[assignment]
DEFAULT_MODEL_ID = BAYMAX_DEFAULT_MODEL_ID
ProfileName = Literal["baymax", "balanced", "lean", "max"]  # type: ignore[misc]

# Tune map for our custom qwen36 engine (RAM_GB auto-sizing + hot pinned experts + dynamic cache).
BAYMAX_PROFILE_TUNING: dict[str, dict[str, Any]] = {
    "baymax": {
        "ctx": 65536,
        "cap": 0,
        "ram_gb": 12.5,
        "hot": 24,
        "warmup": 12,
        "evict": "freq",
        "direct": True,
        "pilot": False,
        "pilot_level": 0,
        "miss_drop_w": 0.0,
        "miss_min_keep": 4,
        "miss_max_per_tok": 0,
        "mtp": True,
        "mtp_drafts": 3,
        "mtp_vocab": 16000,
        "mtp_topk": 4,
        "mtp_win": 2048,
        "hybrid_cores": 2,
        "kv_mode": "q8",
        "prefix_store": False,
        "summary": "12.5 GiB 100%-RAM cap (32K-64K Q8 KV | full top-8 lossless, AVX-VNNI 256-bit, 3-draft MTP, 4P physical cores)",
    },
    "balanced": {
        "ctx": 32768,
        "cap": 0,
        "ram_gb": 11.0,
        "hot": 20,
        "warmup": 12,
        "evict": "freq",
        "direct": True,
        "pilot": True,
        "pilot_level": 2,
        "miss_drop_w": 0.0,
        "miss_min_keep": 4,
        "miss_max_per_tok": 0,
        "mtp": True,
        "mtp_drafts": 7,
        "mtp_vocab": 16000,
        "kv_mode": "q8",
        "prefix_store": False,
        "summary": "11.0 GiB cap (32K Q8 KV | exact lossless top-8 + skew caps + PILOT=2 + 7-draft MTP 16k vocab, zero dead prefix reserve)",
    },
    "lean": {
        "ctx": 16384,
        "cap": 0,
        "ram_gb": 9.5,
        "hot": 16,
        "warmup": 8,
        "evict": "freq",
        "direct": True,
        "pilot": True,
        "mtp": False,
        "mtp_drafts": 0,
        "mtp_vocab": 0,
        "kv_mode": "q8",
        "prefix_store": False,
        "summary": "9.5 GiB light cap (16K Q8 KV | ~5.5 GiB OS headroom, MTP off)",
    },
}


def profile_tuning(profile: EngineProfile) -> dict[str, Any]:
    """Return Baymax qwen36 RAM/cache/MTP tuning parameters for a profile."""
    key = "baymax" if profile.name == "max" else profile.name
    return dict(BAYMAX_PROFILE_TUNING.get(key, BAYMAX_PROFILE_TUNING["baymax"]))


# Populate PROFILES consistently so UI/tests inspect exact Baymax 12.5/11.0/9.5 GiB specs.
PROFILES["baymax"] = EngineProfile(
    name="baymax",
    ctx=65536,
    cap=0,
    mtp_drafts=3,
    prefix_disk=True,
    prefix_store=False,
    summary=BAYMAX_PROFILE_TUNING["baymax"]["summary"],
)
PROFILES["balanced"] = EngineProfile(
    name="balanced",
    ctx=32768,
    cap=0,
    mtp_drafts=7,
    prefix_disk=False,
    prefix_store=False,
    summary=BAYMAX_PROFILE_TUNING["balanced"]["summary"],
)
PROFILES["lean"] = EngineProfile(
    name="lean",
    ctx=16384,
    cap=0,
    mtp_drafts=0,
    prefix_disk=False,
    prefix_store=False,
    summary=BAYMAX_PROFILE_TUNING["lean"]["summary"],
)
PROFILES["max"] = PROFILES["baymax"]


def resolve_profile(name: str | None) -> EngineProfile:
    """Look up a named profile or raise ValueError on invalid names."""
    key = (name or BAYMAX_DEFAULT_PROFILE).strip().lower()
    if key not in PROFILES:
        valid = ", ".join(PROFILES)
        raise ValueError(f"Unknown engine profile {name!r}; expected one of: {valid}")
    return PROFILES[key]  # type: ignore[index]


def resolve_runtime(paths: EnginePaths) -> tuple[Path, Path, bool]:
    """Return `(launcher, engine_binary, is_custom_native)` preferring local native build."""
    if (
        paths.native_engine.is_file()
        and os.access(paths.native_engine, os.X_OK)
        and paths.native_launcher.is_file()
    ):
        return paths.native_launcher, paths.native_engine, True
    if (
        paths.fallback_engine.is_file()
        and os.access(paths.fallback_engine, os.X_OK)
        and paths.fallback_launcher.is_file()
    ):
        return paths.fallback_launcher, paths.fallback_engine, False
    raise FileNotFoundError(
        f"No runnable baymax_engine binary found at {paths.native_engine} or {paths.fallback_engine}."
    )


def build_serve_command(
    profile: EngineProfile,
    paths: EnginePaths,
    launcher: Path,
    *,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    model_id: str = BAYMAX_DEFAULT_MODEL_ID,
) -> list[str]:
    """Build the `coli serve` command line with explicit RAM cap and `qwen36` auto-sizing."""
    tune = profile_tuning(profile)
    cap_val = profile.cap if profile.cap is not None else tune["cap"]
    return [
        sys.executable,
        str(launcher),
        "serve",
        "--model",
        str(paths.model_dir),
        "--host",
        host,
        "--port",
        str(port),
        "--model-id",
        model_id,
        "--ctx",
        str(profile.ctx),
        "--cap",
        str(cap_val),
        "--gpu",
        "none",
    ]


def build_engine_env(
    profile: EngineProfile,
    topology: HardwareTopology,
    *,
    is_custom_native: bool,
    paths: EnginePaths | None = None,
    base_env: dict[str, str] | None = None,
) -> dict[str, str]:
    """Build tuned OpenMP, RAM/SSD caching, MTP, prefix store, and hybrid P/E env vars."""
    tune = profile_tuning(profile)
    env = dict(base_env if base_env is not None else os.environ)
    env.setdefault("PYTHONUNBUFFERED", "1")
    env.setdefault("COLI_VULKAN", "0")
    env.setdefault("COLI_DENSE_I8", "1")
    env.setdefault("COLI_DENSE_IDOT", "1")
    env.setdefault("COLI_LOOKUP", "1" if tune["mtp"] else "0")
    if tune["mtp"]:
        env.setdefault("COLI_LOOKUP_DRAFTS", "5")
    env.setdefault("Q36_KV", str(tune.get("kv_mode", "q8")) if is_custom_native else "f16")
    env.setdefault("COLI_KV_PREFIX", "1")
    env.setdefault("COLI_PREFIX_LOG", "1")
    env.setdefault("COLI_TOOL_SALVAGE", "1")
    # qwen36.c disables COLI_PREFIX_STORE whenever Q36_MTP=1; turning it off here reclaims the dead reserve for experts.
    effective_prefix_store = bool(profile.prefix_store) and not bool(tune["mtp"])
    env.setdefault("COLI_PREFIX_STORE", "1" if effective_prefix_store else "0")
    if effective_prefix_store:
        env.setdefault("COLI_PREFIX_STORE_MB", "64")
    capped_ram = min(float(tune["ram_gb"]), BAYMAX_HARD_RAM_CAP_GIB)
    env.setdefault("RAM_GB", f"{capped_ram:.1f}")
    env.setdefault("Q36_MAXT", str(profile.ctx))
    p_threads = len(topology.p_core_cpus) if topology.p_core_cpus else topology.p_core_count
    env.setdefault("OMP_NUM_THREADS", str(max(1, p_threads)))
    # Hybrid 4P+4E HT + O_DIRECT + PILOT slows sharply under omp_tune active spin-waiting.
    env.setdefault("COLI_NO_OMP_TUNE", "1")

    env.setdefault("Q36_MTP", "1" if tune["mtp"] else "0")
    mtp_drafts_val = str(tune.get("mtp_drafts", profile.mtp_drafts)) if tune["mtp"] else "0"
    env.setdefault("Q36_MTP_DRAFTS", mtp_drafts_val)
    if tune["mtp"] and tune.get("mtp_pmin") is not None:
        env.setdefault("Q36_MTP_PMIN", f"{float(tune['mtp_pmin']):.2f}")
    env.setdefault("Q36_MTP_PSTEP", "1")
    env.setdefault("Q36_MTP_VOCAB", str(tune["mtp_vocab"]))
    if tune.get("mtp_topk") is not None:
        env.setdefault("Q36_MTP_TOPK", str(int(tune["mtp_topk"])))
    if tune.get("mtp_win") is not None:
        env.setdefault("Q36_MTP_WIN", str(int(tune["mtp_win"])))
    if tune.get("hybrid_cores") is not None:
        env.setdefault("Q36_HYBRID_CORES", str(int(tune["hybrid_cores"])))
    env.setdefault("HOT", str(tune["hot"]))
    env.setdefault("WARMUP", str(tune["warmup"]))
    pilot_level = int(tune.get("pilot_level", 2 if tune["pilot"] else 0))
    env.setdefault("PILOT", str(pilot_level))
    env.setdefault("PILOT_THREADS", "4")
    env.setdefault("PF_CHUNK", "16")
    env.setdefault("PF_AHEAD", "1")

    if paths is not None and paths.model_dir:
        env.setdefault("Q36_PIN_FILE", str(paths.model_dir / ".baymax_hot.pin"))
        env.setdefault("Q36_LAYER_CAPS_FILE", str(paths.model_dir / ".baymax_layer_caps.txt"))
        head_file = paths.model_dir / "baymax_gate.bin"
        if head_file.is_file():
            env.setdefault("Q36_BAYMAX_HEAD", str(head_file))

    if is_custom_native:
        env.setdefault("Q36_DIRECT", "1" if tune["direct"] else "0")
        env.setdefault("Q36_EVICT", str(tune["evict"]))
        env.setdefault("Q36_CPU_SEGMENT", "1")
        env.setdefault("Q36_MISS_DROP_W", f"{float(tune.get('miss_drop_w', 0.0)):.2f}")
        env.setdefault("Q36_MISS_MIN_KEEP", str(int(tune.get("miss_min_keep", 4))))
        env.setdefault("Q36_MISS_MAX_PER_TOK", str(int(tune.get("miss_max_per_tok", 0))))
        if pilot_level == 0:
            env.setdefault("Q36_PRELOAD", "1")
            env.setdefault("Q36_PRELOAD_THREADS", str(max(2, min(6, len(topology.e_core_cpus) or 4))))
    else:
        for k in (
            "Q36_DIRECT",
            "Q36_EVICT",
            "Q36_CPU_SEGMENT",
            "Q36_PIN_FILE",
            "Q36_LAYER_CAPS_FILE",
            "Q36_BAYMAX_HEAD",
            "Q36_MISS_DROP_W",
            "Q36_MISS_MIN_KEEP",
            "Q36_MISS_MAX_PER_TOK",
        ):
            env.pop(k, None)
    env.pop("OMP_PLACES", None)
    env.pop("OMP_PROC_BIND", None)

    return env


def probe_health(base_url: str = f"http://{DEFAULT_HOST}:{DEFAULT_PORT}", timeout_s: float = 1.5) -> dict[str, Any] | None:
    """Query baymax_engine `/health` synchronously; return parsed dict or None when offline."""
    url = base_url.rstrip("/") + "/health"
    try:
        with urllib.request.urlopen(url, timeout=timeout_s) as resp:
            if resp.status != 200:
                return None
            return json.loads(resp.read().decode("utf-8"))
    except (OSError, urllib.error.URLError, ValueError):
        return None


def _read_pid_state(paths: EnginePaths) -> dict[str, Any]:
    try:
        return json.loads(paths.state_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _write_state(paths: EnginePaths, payload: dict[str, Any]) -> None:
    paths.state_dir.mkdir(parents=True, exist_ok=True)
    paths.state_file.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _read_proc_comm(pid: int) -> str:
    try:
        return Path(f"/proc/{pid}/comm").read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return ""


def _read_proc_status(pid: int) -> dict[str, str]:
    fields: dict[str, str] = {}
    try:
        raw = Path(f"/proc/{pid}/status").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return fields
    for line in raw.splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            fields[k.strip()] = v.strip()
    return fields


def find_running_processes(port: int = DEFAULT_PORT, paths: EnginePaths | None = None) -> list[dict[str, Any]]:
    """Inspect `/proc` cleanly for gateway (`coli`) and engine (`qwen36`/`qwen38`) PIDs and their CPU masks."""
    resolved = paths or EnginePaths.discover()
    results: list[dict[str, Any]] = []
    tracked = _read_pid_state(resolved)
    tracked_pid = tracked.get("gateway_pid") if isinstance(tracked, dict) else None

    proc_dir = Path("/proc")
    if not proc_dir.is_dir():
        return results

    port_bytes = f"COLI_SERVE_PORT={port}\x00".encode("utf-8")
    for entry in proc_dir.iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        comm = _read_proc_comm(pid)
        if not comm:
            continue
        is_match = False
        role = ""
        if pid == tracked_pid and comm != "systemd-run":
            is_match = True
            role = "gateway"
        elif comm in ("qwen36", "qwen38", "baymax_engine"):
            try:
                environ_raw = (entry / "environ").read_bytes()
                if port_bytes in environ_raw:
                    is_match = True
                    role = "engine"
            except OSError:
                pass
        elif comm.startswith("python"):
            try:
                cmd_raw = (entry / "cmdline").read_bytes().replace(b"\x00", b" ").decode("utf-8", errors="replace")
                if "coli" in cmd_raw and "serve" in cmd_raw and f"--port {port}" in cmd_raw:
                    is_match = True
                    role = "gateway"
            except OSError:
                pass
        if not is_match:
            continue

        status_fields = _read_proc_status(pid)
        rss_kb = 0
        swap_kb = 0
        if "VmRSS" in status_fields:
            parts = status_fields["VmRSS"].split()
            if parts and parts[0].isdigit():
                rss_kb = int(parts[0])
        if "VmSwap" in status_fields:
            parts = status_fields["VmSwap"].split()
            if parts and parts[0].isdigit():
                swap_kb = int(parts[0])
        threads = _read_thread_affinities(entry)
        rss_gib = rss_kb / (1024 * 1024)
        swap_gib = swap_kb / (1024 * 1024)
        results.append(
            {
                "pid": pid,
                "role": role,
                "comm": comm,
                "cpus_allowed": status_fields.get("Cpus_allowed_list", "?"),
                "rss_gib": rss_gib,
                "swap_gib": swap_gib,
                "mem_gib": rss_gib + swap_gib,
                "threads": threads,
            }
        )
    return sorted(results, key=lambda r: (r["role"], r["pid"]))


def read_mem_available_gib() -> float | None:
    """Return current Linux `MemAvailable` in binary GiB from `/proc/meminfo`."""
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("MemAvailable:"):
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    return int(parts[1]) / (1024.0 * 1024.0)
    except OSError:
        return None
    return None


def compute_safe_ram_budget(
    requested_gb: float,
    mem_avail_gib: float | None,
    *,
    hard_cap_gb: float = BAYMAX_HARD_RAM_CAP_GIB,
    os_headroom_gb: float = BAYMAX_MIN_OS_HEADROOM_GIB,
    shrink_below_avail_gb: float = BAYMAX_SHRINK_THRESHOLD_GIB,
) -> tuple[float, str | None]:
    """Keep Baymax fixed at `target` (up to `13.0 GiB`) and only shrink when `MemAvailable < 13.3 GiB`."""
    target = min(float(requested_gb), hard_cap_gb)
    if mem_avail_gib is None or mem_avail_gib >= shrink_below_avail_gb:
        return round(target, 1), None
    safe_ceil = max(7.5, round(mem_avail_gib - os_headroom_gb, 1))
    if target > safe_ceil:
        note = (
            f"Clamped Baymax RAM_GB from {target:.1f} GiB to {safe_ceil:.1f} GiB "
            f"(host MemAvailable={mem_avail_gib:.1f} GiB < {shrink_below_avail_gb:.1f} GiB threshold; "
            f"preserving {os_headroom_gb:.1f} GiB OS headroom)."
        )
        return safe_ceil, note
    return round(target, 1), None


def _stop_conflicting_kedo() -> list[int]:
    """Stop any running `kedo-engine` binary before starting 13 GiB-capped Baymax."""
    proc_dir = Path("/proc")
    if not proc_dir.is_dir():
        return []
    pids: list[int] = []
    for entry in proc_dir.iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        try:
            comm = _read_proc_comm(pid)
            if comm != "kedo-engine":
                continue
            argv = [a for a in (entry / "cmdline").read_bytes().split(b"\x00") if a]
            if argv and Path(argv[0].decode("utf-8", errors="replace")).name == "kedo-engine":
                pids.append(pid)
        except OSError:
            continue
    if not pids:
        return []
    for pid in pids:
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass
    deadline = time.monotonic() + 4.0
    while time.monotonic() < deadline and any(_pid_alive(p) for p in pids):
        time.sleep(0.15)
    for pid in pids:
        if _pid_alive(pid):
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass
    return pids


def _wrap_systemd_memory_guard(cmd: list[str], *, hard_cap_gb: float = BAYMAX_HARD_RAM_CAP_GIB) -> list[str]:
    """Wrap command in a kernel cgroup v2 memory scope (`MemoryMax=13G`, `MemorySwapMax=1G`) when supported."""
    sd_run = shutil.which("systemd-run")
    if not sd_run or os.environ.get("BAYMAX_NO_CGROUP") == "1":
        return cmd
    max_mb = int(hard_cap_gb * 1024)
    high_mb = max(4096, max_mb - 512)
    return [
        sd_run,
        "--user",
        "--scope",
        "-q",
        "-p",
        f"MemoryHigh={high_mb}M",
        "-p",
        f"MemoryMax={max_mb}M",
        "-p",
        "MemorySwapMax=1024M",
        "--",
        *cmd,
    ]


def _read_thread_affinities(proc_entry: Path) -> list[dict[str, str]]:
    tasks_dir = proc_entry / "task"
    out: list[dict[str, str]] = []
    try:
        tids = sorted(tasks_dir.iterdir(), key=lambda p: int(p.name) if p.name.isdigit() else 0)
    except OSError:
        return out
    for t in tids:
        st = _read_proc_status(int(t.name)) if t.name.isdigit() else {}
        if not st:
            continue
        out.append(
            {
                "tid": t.name,
                "name": st.get("Name", "?"),
                "cpus_allowed": st.get("Cpus_allowed_list", "?"),
            }
        )
    return out


def _bind_parent_death_sigkill(expected_ppid: int) -> None:
    """Bind child to die immediately via SIGKILL when Konsole/CLI parent exits (Linux PR_SET_PDEATHSIG)."""
    try:
        import ctypes
        libc = ctypes.CDLL("libc.so.6", use_errno=False)
        libc.prctl(1, signal.SIGKILL, 0, 0, 0)  # PR_SET_PDEATHSIG = 1
    except Exception:
        pass
    if expected_ppid > 1 and os.getppid() != expected_ppid:
        os._exit(0)


def start_engine(
    *,
    profile_name: ProfileName = BAYMAX_DEFAULT_PROFILE,
    paths: EnginePaths | None = None,
    topology: HardwareTopology | None = None,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    model_id: str = BAYMAX_DEFAULT_MODEL_ID,
    wait_s: float = 60.0,
    attached: bool = False,
    parent_pid: int | None = None,
    model_path: str | Path | None = None,
) -> dict[str, Any]:
    """Start baymax_engine gateway pinned to E-cores and wait until `/health` reports ready."""
    p = paths or EnginePaths.discover()
    topo = topology or discover_topology()
    profile = resolve_profile(profile_name)
    base_url = f"http://{host}:{port}"

    existing = probe_health(base_url, timeout_s=1.0)
    if existing is not None:
        state_data = _read_pid_state(p)
        return {
            "status": "already_running",
            "profile": state_data.get("profile", profile.name),
            "url": base_url,
            "health": existing,
            "custom_native": state_data.get("custom_native"),
        }

    if model_path:
        gguf_path = Path(model_path).expanduser()
        if gguf_path.is_file():
            llama_bin = (
                shutil.which("llama-server")
                or (str(Path("/opt/homebrew/bin/llama-server")) if Path("/opt/homebrew/bin/llama-server").is_file() else None)
                or (str(Path("/usr/local/bin/llama-server")) if Path("/usr/local/bin/llama-server").is_file() else None)
                or (str(p.root / "llama-cpp" / "llama-server") if (p.root / "llama-cpp" / "llama-server").is_file() else None)
            )
            if not llama_bin:
                raise FileNotFoundError(
                    "llama-server not found. Install it on macOS with `brew install llama.cpp` "
                    "(or install llama.cpp on Linux/Windows)."
                )
            p.state_dir.mkdir(parents=True, exist_ok=True)
            cmd = [
                llama_bin,
                "-m", str(gguf_path),
                "--host", host,
                "--port", str(port),
                "--ctx-size", str(min(profile.ctx, 16384)),
                "--n-gpu-layers", "99",
                "--alias", model_id,
                "--jinja",
            ]
            log_handle = p.serve_log.open("a", encoding="utf-8", errors="replace")
            log_handle.write(f"\n=== start llama-server model={gguf_path} cmd={' '.join(cmd)}\n")
            log_handle.flush()
            proc = subprocess.Popen(
                cmd,
                stdout=log_handle,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                start_new_session=not attached,
            )
            p.pid_file.write_text(str(proc.pid), encoding="utf-8")
            p.state_file.write_text(
                json.dumps({"pid": proc.pid, "profile": profile.name, "url": base_url, "custom_native": False, "model_path": str(gguf_path)}),
                encoding="utf-8",
            )
            deadline = time.monotonic() + float(wait_s)
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    tail = p.serve_log.read_text(encoding="utf-8", errors="replace")[-1200:]
                    raise RuntimeError(f"llama-server exited early (code {proc.returncode}). Log:\n{tail}")
                health = probe_health(base_url, timeout_s=1.0)
                if health is not None:
                    return {
                        "status": "started",
                        "profile": profile.name,
                        "url": base_url,
                        "health": health,
                        "custom_native": False,
                        "warnings": [],
                    }
                time.sleep(0.25)
            raise RuntimeError(f"Timed out waiting for llama-server at {base_url}. Check log: {p.serve_log}")

    if not p.model_dir.is_dir():
        raise FileNotFoundError(f"Model directory not found: {p.model_dir}")

    launcher, engine_bin, is_custom = resolve_runtime(p)
    stopped_kedo = _stop_conflicting_kedo()
    if stopped_kedo:
        time.sleep(0.25)

    cmd = build_serve_command(profile, p, launcher, host=host, port=port, model_id=model_id)
    env = build_engine_env(profile, topo, is_custom_native=is_custom, paths=p)
    extra_warnings: list[str] = []
    if stopped_kedo:
        extra_warnings.append(f"Stopped running Kedo Engine PID(s) {stopped_kedo} to keep total RAM within 13 GiB.")

    mem_avail = read_mem_available_gib()
    req_gb = float(env.get("RAM_GB", f"{profile_tuning(profile)['ram_gb']:.1f}"))
    safe_gb, clamp_note = compute_safe_ram_budget(req_gb, mem_avail)
    env["RAM_GB"] = f"{safe_gb:.1f}"
    if clamp_note:
        extra_warnings.append(clamp_note)

    watch_pid = int(parent_pid or os.getpid())
    if attached:
        env["Q36_PARENT_DEATH_SIG"] = str(watch_pid)
        launch_cmd = cmd
    else:
        launch_cmd = _wrap_systemd_memory_guard(cmd)

    p.state_dir.mkdir(parents=True, exist_ok=True)
    log_handle = p.serve_log.open("a", encoding="utf-8", errors="replace")
    log_handle.write(
        f"\n=== start profile={profile.name} native={is_custom} attached={attached} ram_gb={env['RAM_GB']} "
        f"cap_max={BAYMAX_HARD_RAM_CAP_GIB} e_cores={topo.e_core_range} p_cores={topo.p_core_range} cmd={' '.join(launch_cmd)}\n"
    )
    log_handle.flush()

    e_cores = topo.e_core_cpus
    cli_pid = os.getpid()

    def _preexec() -> None:
        if attached:
            _bind_parent_death_sigkill(cli_pid)
            # Keep Konsole cgroup/session (no setsid) while moving coli serve + qwen36
            # out of the foreground TTY process group so Ctrl+C cancels only the prompt.
            try:
                os.setpgid(0, 0)
            except OSError:
                pass
            try:
                signal.signal(signal.SIGINT, signal.SIG_IGN)
            except (OSError, ValueError):
                pass
        # Pin the Python gateway + HTTP/SSE workers cleanly to efficiency cores.
        if e_cores:
            pin_process_to_cpus(e_cores)

    proc = subprocess.Popen(
        launch_cmd,
        cwd=str(launcher.parent),
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=log_handle,
        stderr=subprocess.STDOUT,
        start_new_session=not attached,
        preexec_fn=_preexec if (attached or e_cores) else None,
    )
    log_handle.close()

    p.pid_file.write_text(f"{proc.pid}\n", encoding="utf-8")
    _write_state(
        p,
        {
            "gateway_pid": proc.pid,
            "profile": profile.name,
            "ctx": profile.ctx,
            "cap": profile.cap,
            "custom_native": is_custom,
            "engine_bin": str(engine_bin),
            "launcher": str(launcher),
            "url": base_url,
            "model_id": model_id,
            "e_cores": topo.e_core_range,
            "p_cores": topo.p_core_range,
            "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
    )

    deadline = time.monotonic() + wait_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            tail = ""
            try:
                tail = "\n".join(p.serve_log.read_text(encoding="utf-8", errors="replace").splitlines()[-20:])
            except OSError:
                pass
            raise RuntimeError(f"baymax_engine exited early (code {proc.returncode}). Log tail:\n{tail}")
        health = probe_health(base_url, timeout_s=1.0)
        if health is not None and (health.get("status") == "ok" or health.get("state") == "ready"):
            return {
                "status": "started",
                "pid": proc.pid,
                "profile": profile.name,
                "url": base_url,
                "custom_native": is_custom,
                "engine_bin": str(engine_bin),
                "health": health,
                "warnings": extra_warnings + _startup_warnings(topo),
            }
        time.sleep(0.1)

    return {
        "status": "loading",
        "pid": proc.pid,
        "profile": profile.name,
        "url": base_url,
        "custom_native": is_custom,
        "engine_bin": str(engine_bin),
        "warnings": extra_warnings + _startup_warnings(topo),
    }


def _startup_warnings(topo: HardwareTopology) -> list[str]:
    notes: list[str] = []
    if topo.platform_profile not in ("performance", "unknown"):
        notes.append(
            f"Laptop power profile is `{topo.platform_profile}` (switch to `performance` in KDE power settings for full P-core & memory clock speed)."
        )
    if topo.no_turbo == 1:
        notes.append("Intel Turbo Boost is currently disabled (`intel_pstate/no_turbo=1`).")
    return notes


def stop_engine(paths: EnginePaths | None = None, *, port: int = DEFAULT_PORT, fast_timeout_s: float = 2.0) -> dict[str, Any]:
    """Immediately stop gateway + engine processes and release all RAM within ~2 seconds."""
    p = paths or EnginePaths.discover()
    stopped: list[int] = []
    state = _read_pid_state(p)

    def _collect_pids() -> list[int]:
        pids = {int(proc_info["pid"]) for proc_info in find_running_processes(port=port, paths=p)}
        gw_pid = state.get("gateway_pid") if isinstance(state, dict) else None
        if isinstance(gw_pid, int) and _pid_alive(gw_pid):
            pids.add(gw_pid)
        if p.pid_file.is_file():
            try:
                raw_pid = int(p.pid_file.read_text(encoding="utf-8").strip())
                if _pid_alive(raw_pid):
                    pids.add(raw_pid)
            except (OSError, ValueError):
                pass
        return sorted(pids)

    for pid in _collect_pids():
        if _pid_alive(pid):
            try:
                os.kill(pid, signal.SIGTERM)
                stopped.append(pid)
            except OSError:
                pass

    deadline = time.monotonic() + fast_timeout_s
    while time.monotonic() < deadline and _collect_pids():
        time.sleep(0.1)

    for pid in _collect_pids():
        if _pid_alive(pid):
            try:
                os.kill(pid, signal.SIGKILL)
                stopped.append(pid)
            except OSError:
                pass

    kill_deadline = time.monotonic() + 1.0
    while time.monotonic() < kill_deadline and _collect_pids():
        time.sleep(0.05)

    for f in (p.pid_file, p.state_file):
        try:
            f.unlink(missing_ok=True)
        except OSError:
            pass

    remaining = find_running_processes(port=port, paths=p)
    return {
        "stopped_pids": sorted(set(stopped)),
        "remaining": remaining,
        "offline": probe_health(f"http://{DEFAULT_HOST}:{port}", timeout_s=0.4) is None,
    }


def apply_and_build_native(
    paths: EnginePaths | None = None,
    topology: HardwareTopology | None = None,
    *,
    clean: bool = False,
) -> dict[str, Any]:
    """Ensure native Raptor Lake-H C engine `baymax_engine` is built with `-march=native -flto`."""
    p = paths or EnginePaths.discover()
    topo = topology or discover_topology()

    if not p.colibri_c_dir.is_dir():
        return {"ok": False, "error": f"baymax_engine source dir missing: {p.colibri_c_dir}"}

    patch_status = _ensure_patch_applied(p)
    if not topo.native_build_ready:
        pkgs = " ".join(topo.missing_dnf_packages)
        return {
            "ok": False,
            "patch": patch_status,
            "error": "Native C compiler toolchain is missing.",
            "install_command": f"sudo dnf install -y {pkgs} && baymax build",
            "missing": topo.missing_dnf_packages,
        }

    if clean:
        subprocess.run(["make", "-C", str(p.colibri_c_dir), "clean"], check=False)

    cmd = ["make", "-C", str(p.colibri_c_dir), "qwen36", "ARCH=native", "LTO=1"]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    return {
        "ok": proc.returncode == 0 and p.native_engine.is_file(),
        "returncode": proc.returncode,
        "patch": patch_status,
        "binary": str(p.native_engine),
        "command": " ".join(cmd),
        "output_tail": "\n".join(proc.stdout.splitlines()[-25:]),
    }


def _ensure_patch_applied(paths: EnginePaths) -> str:
    if not paths.patch_file.is_file():
        return "no_patch_file"
    repo_dir = paths.colibri_c_dir.parent
    # Check whether the patch is already applied cleanly in reverse (`git apply --check -R`).
    check_rev = subprocess.run(
        ["git", "-C", str(repo_dir), "apply", "--check", "-R", str(paths.patch_file)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if check_rev.returncode == 0:
        return "already_applied"
    check_fwd = subprocess.run(
        ["git", "-C", str(repo_dir), "apply", "--check", str(paths.patch_file)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if check_fwd.returncode == 0:
        subprocess.run(["git", "-C", str(repo_dir), "apply", str(paths.patch_file)], check=True)
        return "applied"
    return f"patch_conflict: {check_fwd.stderr.strip()}"


def engine_status_snapshot(
    paths: EnginePaths | None = None,
    topology: HardwareTopology | None = None,
    *,
    port: int = DEFAULT_PORT,
) -> dict[str, Any]:
    """Return structured live engine, profile, memory, and CPU-affinity telemetry."""
    p = paths or EnginePaths.discover()
    topo = topology or discover_topology()
    base_url = f"http://{DEFAULT_HOST}:{port}"
    health = probe_health(base_url, timeout_s=1.0)
    procs = find_running_processes(port=port, paths=p)
    state = _read_pid_state(p)
    try:
        launcher, engine_bin, is_custom = resolve_runtime(p)
    except FileNotFoundError:
        launcher, engine_bin, is_custom = None, None, False

    return {
        "online": health is not None,
        "url": base_url,
        "health": health,
        "profile": state.get("profile", DEFAULT_PROFILE),
        "custom_native_built": p.native_engine.is_file(),
        "active_engine_bin": str(engine_bin) if engine_bin else None,
        "active_launcher": str(launcher) if launcher else None,
        "using_custom_native": is_custom,
        "processes": procs,
        "topology": asdict(topo),
    }


def model_status_snapshot(paths: EnginePaths | None = None) -> dict[str, Any]:
    """Return active model, installed models, and llmfan46 Qwen3.6-35B-A3B Q4_K_M download progress."""
    p = paths or EnginePaths.discover()
    models_root = p.root / "models"
    dl_dir = models_root / "_downloads"
    target_dir = models_root / "qwen36-35b-heretic"
    installed = sorted(
        d.name
        for d in (models_root.iterdir() if models_root.is_dir() else [])
        if d.is_dir() and not d.name.startswith("_") and (d / "gguf.json").is_file()
    )
    final_gguf = target_dir / BAYMAX_MODEL_FILE
    packed_gguf = target_dir / "model.colibri.gguf"
    part_gguf = dl_dir / f"{BAYMAX_MODEL_FILE}.part"
    if packed_gguf.is_file():
        cur_bytes = packed_gguf.stat().st_size
        cur_done = True
    elif final_gguf.is_file():
        cur_bytes = final_gguf.stat().st_size
        cur_done = cur_bytes == BAYMAX_MODEL_BYTES
    elif part_gguf.is_file():
        cur_bytes = part_gguf.stat().st_size
        cur_done = False
    else:
        cur_bytes = 0
        cur_done = False

    dl_files = [
        {
            "file": BAYMAX_MODEL_FILE,
            "bytes": cur_bytes,
            "expected_bytes": BAYMAX_MODEL_BYTES,
            "done": cur_done,
        }
    ]
    return {
        "active_model_dir": str(p.model_dir),
        "active_model_name": p.model_dir.name,
        "installed_models": installed,
        "download_dir": str(dl_dir),
        "download_bytes": cur_bytes,
        "download_total_bytes": BAYMAX_MODEL_BYTES,
        "download_pct": round(100.0 * min(cur_bytes, BAYMAX_MODEL_BYTES) / BAYMAX_MODEL_BYTES, 2),
        "download_files": dl_files,
        "imported": (target_dir / "gguf.json").is_file(),
        "packed": packed_gguf.is_file(),
    }


def set_active_model(name_or_path: str, paths: EnginePaths | None = None) -> Path:
    """Persist the default active model directory in `models/active.txt`."""
    p = paths or EnginePaths.discover()
    models_root = p.root / "models"
    cand = Path(name_or_path).expanduser()
    resolved = cand.resolve() if cand.is_absolute() else (models_root / name_or_path).resolve()
    if not (resolved / "gguf.json").is_file():
        raise FileNotFoundError(f"Not an imported Colibri model directory (missing gguf.json): {resolved}")
    models_root.mkdir(parents=True, exist_ok=True)
    (models_root / "active.txt").write_text(f"{resolved.name}\n", encoding="utf-8")
    return resolved


def _download_with_rich_progress(
    *,
    url: str,
    dst: Path,
    label: str,
    expected_size: int | None = None,
    headers: dict[str, str] | None = None,
) -> None:
    """Resume downloading `url` into `dst` via `curl` while rendering Rich speed & ETA."""
    from rich.console import Console
    from rich.progress import (
        BarColumn,
        DownloadColumn,
        Progress,
        TextColumn,
        TimeRemainingColumn,
        TransferSpeedColumn,
    )

    dst.parent.mkdir(parents=True, exist_ok=True)
    initial_bytes = dst.stat().st_size if dst.is_file() else 0
    cmd = [
        "curl",
        "-sS",
        "-fL",
        "-C",
        "-",
        "--retry",
        "99",
        "--retry-delay",
        "5",
        "--retry-all-errors",
    ]
    for hk, hv in (headers or {}).items():
        if hk and hv:
            cmd.extend(["-H", f"{hk}: {hv}"])
    cmd.extend(["-o", str(dst), url])
    total_target = expected_size if expected_size and expected_size > 0 else None
    console = Console(highlight=False)
    progress = Progress(
        TextColumn("[bold #FFC799]{task.description}[/]"),
        BarColumn(complete_style="#FFC799", finished_style="#98C379"),
        TextColumn("[bold]{task.percentage:>5.1f}%[/]"),
        DownloadColumn(binary_units=True),
        TransferSpeedColumn(),
        TextColumn("ETA"),
        TimeRemainingColumn(),
        console=console,
        refresh_per_second=4,
    )
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    try:
        with progress:
            tid = progress.add_task(label, total=total_target, completed=initial_bytes)
            progress.reset(tid, total=total_target, completed=initial_bytes)
            while proc.poll() is None:
                cur = dst.stat().st_size if dst.is_file() else 0
                progress.update(tid, completed=min(cur, total_target) if total_target else cur)
                time.sleep(0.25)
            final = dst.stat().st_size if dst.is_file() else 0
            progress.update(tid, completed=min(final, total_target) if total_target else final)
    except KeyboardInterrupt:
        proc.terminate()
        proc.wait(timeout=5)
        raise

    if proc.returncode != 0:
        err = proc.stderr.read().strip() if proc.stderr else f"curl exited with {proc.returncode}"
        raise RuntimeError(f"Download failed for {label}: {err}")


def install_baymax_model(
    paths: EnginePaths | None = None,
    *,
    pack_experts: bool = False,
) -> dict[str, Any]:
    """Download/finalize llmfan46 Qwen3.6-35B-A3B Q4_K_M GGUF, import it, and activate."""
    import shutil

    p = paths or EnginePaths.discover()
    models_root = p.root / "models"
    dl_dir = models_root / "_downloads"
    target_dir = models_root / "qwen36-35b-heretic"
    target_dir.mkdir(parents=True, exist_ok=True)
    dl_dir.mkdir(parents=True, exist_ok=True)

    dst_gguf = target_dir / BAYMAX_MODEL_FILE
    part_gguf = dl_dir / f"{BAYMAX_MODEL_FILE}.part"
    if not dst_gguf.is_file() or dst_gguf.stat().st_size < BAYMAX_MODEL_BYTES:
        _download_with_rich_progress(
            url=BAYMAX_MODEL_URL,
            dst=part_gguf,
            label=BAYMAX_MODEL_FILE,
            expected_size=BAYMAX_MODEL_BYTES,
        )
        shutil.move(str(part_gguf), str(dst_gguf))

    import_script = p.colibri_c_dir / "tools" / "gguf_import.py"
    mode = "copy" if pack_experts else "link"
    subprocess.run(
        [sys.executable, str(import_script), str(dst_gguf), str(target_dir), "--mode", mode],
        check=True,
    )
    if pack_experts and (target_dir / "model.colibri.gguf").is_file():
        dst_gguf.unlink(missing_ok=True)

    stop_engine(p)
    set_active_model(target_dir.name, p)
    new_paths = EnginePaths.discover(root=p.root)
    start_res = start_engine(profile_name=BAYMAX_DEFAULT_PROFILE, paths=new_paths, wait_s=90.0)
    stop_engine(new_paths)
    return {
        "ok": True,
        "active_model": str(target_dir),
        "mode": mode,
        "smoke_status": start_res.get("status"),
    }


def install_abliterated_model(paths: EnginePaths | None = None, *, keep_old: bool = False) -> dict[str, Any]:
    """Alias to `install_baymax_model` for callers using the previous entrypoint name."""
    del keep_old
    return install_baymax_model(paths=paths)
