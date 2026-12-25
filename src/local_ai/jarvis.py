"""Jarvis fast sidekick manager (llama.cpp server + screenshot capture for 2B/4B VLMs)."""

from __future__ import annotations

import base64
import json
import os
import shutil
import signal
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import httpx
from rich.console import Console
from rich.progress import BarColumn, DownloadColumn, Progress, TextColumn, TimeRemainingColumn, TransferSpeedColumn

from .engine import EnginePaths, find_running_processes, probe_health
from .hardware import HardwareTopology, discover_topology

JarvisTier = Literal["2b", "4b"]

DEFAULT_JARVIS_HOST = "127.0.0.1"
DEFAULT_JARVIS_PORT = 8001
DEFAULT_JARVIS_TIER: JarvisTier = "2b"


@dataclass(frozen=True)
class JarvisModelSpec:
    """GGUF model + multimodal projector pair for llama.cpp."""

    tier: JarvisTier
    alias: str
    model_rel: str
    mmproj_rel: str
    model_url: str
    mmproj_url: str
    ctx: int
    summary: str


JARVIS_MODELS: dict[JarvisTier, JarvisModelSpec] = {
    "2b": JarvisModelSpec(
        tier="2b",
        alias="jarvis-2b",
        model_rel="jarvis-2b/Huihui-Qwen3.5-2B-abliterated.Q4_K_M.gguf",
        mmproj_rel="jarvis-2b/Huihui-Qwen3.5-2B-abliterated.mmproj-Q8_0.gguf",
        model_url="https://huggingface.co/mradermacher/Huihui-Qwen3.5-2B-abliterated-GGUF/resolve/main/Huihui-Qwen3.5-2B-abliterated.Q4_K_M.gguf",
        mmproj_url="https://huggingface.co/mradermacher/Huihui-Qwen3.5-2B-abliterated-GGUF/resolve/main/Huihui-Qwen3.5-2B-abliterated.mmproj-Q8_0.gguf",
        ctx=8192,
        summary="Huihui-Qwen3.5-2B abliterated Q4_K_M + mmproj (fast helper, ~27+ tok/s)",
    ),
    "4b": JarvisModelSpec(
        tier="4b",
        alias="jarvis-4b",
        model_rel="jarvis-4b/Huihui-Qwen3.5-4B-abliterated.IQ4_XS.gguf",
        mmproj_rel="jarvis-4b/Huihui-Qwen3.5-4B-abliterated.mmproj-Q8_0.gguf",
        model_url="https://huggingface.co/mradermacher/Huihui-Qwen3.5-4B-abliterated-GGUF/resolve/main/Huihui-Qwen3.5-4B-abliterated.IQ4_XS.gguf",
        mmproj_url="https://huggingface.co/mradermacher/Huihui-Qwen3.5-4B-abliterated-GGUF/resolve/main/Huihui-Qwen3.5-4B-abliterated.mmproj-Q8_0.gguf",
        ctx=8192,
        summary="Huihui-Qwen3.5-4B abliterated IQ4_XS + mmproj (sharper screenshot OCR/logic)",
    ),
}


def resolve_jarvis_spec(tier: str | None) -> JarvisModelSpec:
    key = (tier or DEFAULT_JARVIS_TIER).strip().lower()
    if key not in JARVIS_MODELS:
        raise ValueError(f"Unknown Jarvis tier {tier!r}; expected one of {tuple(JARVIS_MODELS)}")
    return JARVIS_MODELS[key]  # type: ignore[index]


def _download_file_resumable(url: str, dst: Path, label: str, console: Console) -> Path:
    """Download a GGUF artifact with HTTP Range resume and a `#FFC799` Rich meter."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_name(dst.name + ".part")
    existing = part.stat().st_size if part.is_file() else 0

    headers: dict[str, str] = {}
    if existing > 0:
        headers["Range"] = f"bytes={existing}-"

    timeout = httpx.Timeout(connect=20.0, read=120.0, write=20.0, pool=10.0)
    with httpx.Client(follow_redirects=True, timeout=timeout) as client:
        with client.stream("GET", url, headers=headers) as resp:
            if resp.status_code == 416 and existing > 0:
                part.replace(dst)
                return dst
            resp.raise_for_status()

            is_partial = resp.status_code == 206 and existing > 0
            if not is_partial:
                existing = 0

            content_len = resp.headers.get("content-length")
            remaining = int(content_len) if content_len and content_len.isdigit() else None
            total = (existing + remaining) if remaining is not None else None
            mode = "ab" if is_partial else "wb"

            progress = Progress(
                TextColumn("[#FFC799]{task.description}"),
                BarColumn(bar_width=32, complete_style="#FFC799", finished_style="#98C379"),
                DownloadColumn(),
                TransferSpeedColumn(),
                TimeRemainingColumn(),
                console=console,
                transient=False,
            )
            with progress, part.open(mode) as fh:
                task_id = progress.add_task(label, total=total, completed=existing)
                for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                    if chunk:
                        fh.write(chunk)
                        progress.update(task_id, advance=len(chunk))

    if part.stat().st_size < 100_000:
        raise RuntimeError(f"Downloaded file {part} unexpectedly small ({part.stat().st_size} bytes)")
    part.replace(dst)
    return dst


def download_jarvis_model(
    tier: str | None = None,
    *,
    paths: EnginePaths | None = None,
    console: Console | None = None,
) -> dict[str, Path]:
    """Ensure both the GGUF model and multimodal projector for `tier` are downloaded."""
    p = paths or EnginePaths.discover()
    spec = resolve_jarvis_spec(tier)
    out_console = console or Console()
    model_path = p.root / "models" / spec.model_rel
    mmproj_path = p.root / "models" / spec.mmproj_rel

    if not mmproj_path.is_file():
        _download_file_resumable(spec.mmproj_url, mmproj_path, f"jarvis-{spec.tier} vision", out_console)
    if not model_path.is_file():
        _download_file_resumable(spec.model_url, model_path, f"jarvis-{spec.tier} model", out_console)
    return {"model": model_path, "mmproj": mmproj_path}


def llama_server_path(paths: EnginePaths) -> Path:
    return paths.root / "llama-cpp" / "llama-server"


def _p_core_hex_masks(topology: HardwareTopology) -> tuple[str, str]:
    """Return `(decode_mask_with_ht, prefill_mask_phys_only)` hex strings for llama-server."""
    if topology.p_core_cpus:
        decode_bits = sum(1 << c for c in topology.p_core_cpus)
    else:
        decode_bits = (1 << (os.cpu_count() or 4)) - 1

    if topology.p_core_places:
        phys_bits = sum(1 << place[0] for place in topology.p_core_places)
    elif topology.p_core_cpus:
        phys_bits = decode_bits
    else:
        phys_bits = decode_bits

    return f"0x{decode_bits:X}", f"0x{phys_bits:X}"


def build_llama_server_command(
    spec: JarvisModelSpec,
    paths: EnginePaths,
    topology: HardwareTopology,
    *,
    host: str = DEFAULT_JARVIS_HOST,
    port: int = DEFAULT_JARVIS_PORT,
    idle_sleep_s: int = 300,
    reasoning_on: bool = False,
) -> list[str]:
    """Build P-core-optimized llama-server command line for Jarvis 2B/4B."""
    llama_bin = llama_server_path(paths)
    model_path = paths.root / "models" / spec.model_rel
    mmproj_path = paths.root / "models" / spec.mmproj_rel

    decode_threads = max(1, len(topology.p_core_cpus) or (os.cpu_count() or 4))
    batch_threads = max(1, topology.p_core_count)
    decode_mask, batch_mask = _p_core_hex_masks(topology)

    cmd = [
        str(llama_bin),
        "-m",
        str(model_path),
        "--host",
        host,
        "--port",
        str(port),
        "--alias",
        spec.alias,
        "-c",
        str(spec.ctx),
        "-t",
        str(decode_threads),
        "-C",
        decode_mask,
        "--cpu-strict",
        "1",
        "-tb",
        str(batch_threads),
        "-Cb",
        batch_mask,
        "--cpu-strict-batch",
        "1",
        "--threads-http",
        "2",
        "--poll",
        "80",
        "-fa",
        "on",
        "--jinja",
        "--reasoning-format",
        "deepseek",
        "--reasoning",
        "on" if reasoning_on else "off",
        "--no-warmup",
    ]
    if mmproj_path.is_file():
        cmd.extend(["--mmproj", str(mmproj_path)])
    if idle_sleep_s > 0:
        cmd.extend(["--sleep-idle-seconds", str(idle_sleep_s)])
    return cmd


def _jarvis_state_file(paths: EnginePaths) -> Path:
    return paths.state_dir / "jarvis_state.json"


def _jarvis_log_file(paths: EnginePaths) -> Path:
    return paths.state_dir / "jarvis.log"


def _read_jarvis_state(paths: EnginePaths) -> dict[str, Any]:
    try:
        return json.loads(_jarvis_state_file(paths).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def start_jarvis_server(
    *,
    tier: JarvisTier = DEFAULT_JARVIS_TIER,
    paths: EnginePaths | None = None,
    topology: HardwareTopology | None = None,
    host: str = DEFAULT_JARVIS_HOST,
    port: int = DEFAULT_JARVIS_PORT,
    idle_sleep_s: int = 300,
    wait_s: float = 30.0,
) -> dict[str, Any]:
    """Start llama-server for Jarvis (`2b` or `4b`) if offline and wait for `/health`."""
    p = paths or EnginePaths.discover()
    topo = topology or discover_topology()
    spec = resolve_jarvis_spec(tier)
    base_url = f"http://{host}:{port}"

    existing = probe_health(base_url, timeout_s=0.8)
    state = _read_jarvis_state(p)
    if existing is not None:
        if state.get("tier") == spec.tier:
            return {
                "status": "already_running",
                "tier": spec.tier,
                "alias": spec.alias,
                "url": base_url,
                "health": existing,
            }
        # Running another Jarvis tier -> restart cleanly onto requested tier.
        stop_jarvis_server(paths=p, port=port)

    llama_bin = llama_server_path(p)
    if not llama_bin.is_file():
        raise FileNotFoundError(f"llama-server not found at {llama_bin}")
    model_path = p.root / "models" / spec.model_rel
    if not model_path.is_file():
        raise FileNotFoundError(f"Jarvis model not downloaded yet: {model_path}")

    cmd = build_llama_server_command(spec, p, topo, host=host, port=port, idle_sleep_s=idle_sleep_s)
    p.state_dir.mkdir(parents=True, exist_ok=True)
    log_handle = _jarvis_log_file(p).open("a", encoding="utf-8", errors="replace")
    log_handle.write(f"\n=== jarvis start tier={spec.tier} cmd={' '.join(cmd)}\n")
    log_handle.flush()

    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = f"{llama_bin.parent}:{env.get('LD_LIBRARY_PATH', '')}".rstrip(":")

    proc = subprocess.Popen(
        cmd,
        cwd=str(llama_bin.parent),
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=log_handle,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    log_handle.close()

    _jarvis_state_file(p).write_text(
        json.dumps(
            {
                "pid": proc.pid,
                "tier": spec.tier,
                "alias": spec.alias,
                "model": str(model_path),
                "url": base_url,
                "port": port,
                "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    deadline = time.monotonic() + wait_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            tail = ""
            try:
                tail = "\n".join(_jarvis_log_file(p).read_text(encoding="utf-8", errors="replace").splitlines()[-20:])
            except OSError:
                pass
            raise RuntimeError(f"llama-server exited early (code {proc.returncode}). Log:\n{tail}")
        health = probe_health(base_url, timeout_s=0.8)
        if health is not None and health.get("status") == "ok":
            return {
                "status": "started",
                "pid": proc.pid,
                "tier": spec.tier,
                "alias": spec.alias,
                "url": base_url,
                "health": health,
            }
        time.sleep(0.2)

    return {
        "status": "loading",
        "pid": proc.pid,
        "tier": spec.tier,
        "alias": spec.alias,
        "url": base_url,
    }


def stop_jarvis_server(paths: EnginePaths | None = None, *, port: int = DEFAULT_JARVIS_PORT) -> dict[str, Any]:
    """Stop the Jarvis llama-server cleanly and remove its PID state."""
    p = paths or EnginePaths.discover()
    state = _read_jarvis_state(p)
    stopped: list[int] = []
    pids: set[int] = set()
    if isinstance(state.get("pid"), int):
        pids.add(int(state["pid"]))

    proc_dir = Path("/proc")
    if proc_dir.is_dir():
        for entry in proc_dir.iterdir():
            if not entry.name.isdigit():
                continue
            try:
                cmd = (entry / "cmdline").read_bytes().replace(b"\x00", b" ").decode("utf-8", errors="replace")
                if "llama-server" in cmd and f"--port {port}" in cmd:
                    pids.add(int(entry.name))
            except OSError:
                continue

    for pid in sorted(pids):
        try:
            os.kill(pid, signal.SIGTERM)
            stopped.append(pid)
        except OSError:
            pass

    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline and probe_health(f"http://{DEFAULT_JARVIS_HOST}:{port}", timeout_s=0.4) is not None:
        time.sleep(0.2)

    _jarvis_state_file(p).unlink(missing_ok=True)
    return {
        "stopped_pids": stopped,
        "offline": probe_health(f"http://{DEFAULT_JARVIS_HOST}:{port}", timeout_s=0.4) is None,
    }


def jarvis_status_snapshot(paths: EnginePaths | None = None, *, port: int = DEFAULT_JARVIS_PORT) -> dict[str, Any]:
    p = paths or EnginePaths.discover()
    base_url = f"http://{DEFAULT_JARVIS_HOST}:{port}"
    health = probe_health(base_url, timeout_s=0.6)
    state = _read_jarvis_state(p)
    pid = state.get("pid")
    proc_info: dict[str, Any] | None = None
    if isinstance(pid, int) and Path(f"/proc/{pid}/status").is_file():
        status_raw = Path(f"/proc/{pid}/status").read_text(encoding="utf-8", errors="replace")
        rss_kb = 0
        cpus = "?"
        for line in status_raw.splitlines():
            if line.startswith("VmRSS:"):
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    rss_kb = int(parts[1])
            elif line.startswith("Cpus_allowed_list:"):
                cpus = line.split(":", 1)[1].strip()
        proc_info = {"pid": pid, "rss_gib": round(rss_kb / (1024 * 1024), 2), "cpus": cpus}

    installed = {
        t: (p.root / "models" / spec.model_rel).is_file()
        for t, spec in JARVIS_MODELS.items()
    }
    return {
        "online": health is not None,
        "url": base_url,
        "tier": state.get("tier", DEFAULT_JARVIS_TIER),
        "alias": state.get("alias", JARVIS_MODELS[DEFAULT_JARVIS_TIER].alias),
        "installed_tiers": installed,
        "process": proc_info,
        "health": health,
    }


def capture_screenshot(out_path: Path | None = None) -> Path:
    """Capture a full-screen Wayland/X11 PNG silently via KDE Spectacle."""
    spectacle = shutil.which("spectacle")
    if not spectacle:
        raise FileNotFoundError("KDE spectacle not found on PATH; cannot capture screenshot automatically.")
    target = out_path or (EnginePaths.discover().state_dir / "jarvis_screen.png")
    target.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([spectacle, "-b", "-n", "-f", "-o", str(target)], check=True, timeout=15)
    if not target.is_file():
        raise RuntimeError(f"Spectacle did not produce screenshot at {target}")
    return target


def encode_image_data_url(image_path: Path) -> str:
    """Return a base64 PNG/JPEG data URI suitable for OpenAI `image_url` blocks."""
    ext = image_path.suffix.lower().lstrip(".") or "png"
    mime = "jpeg" if ext in ("jpg", "jpeg") else ext
    b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
    return f"data:image/{mime};base64,{b64}"
