"""First-run interactive onboarding, hardware detection, model selector & speed estimator for Baymax ♥."""

from __future__ import annotations

import getpass
import json
import os
import platform
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import httpx
from rich.console import Console
from rich.panel import Panel
from rich.progress import BarColumn, DownloadColumn, Progress, TextColumn, TransferSpeedColumn
from rich.table import Table
from rich.text import Text

BAYMAX_VERSION = "1.0.0"
BAYMAX_CREATOR_TAG = "Baymax ♥ — made by Apoorv Sandilya"
ACCENT_HEX = "#FFC799"
MUTED_HEX = "#8C8C98"


@dataclass
class UserProfile:
    """Persisted local user & hardware onboarding profile (`<memory_root>/profile.json`)."""

    user_name: str = ""
    projects_dir: str = str(Path.home() / "BaymaxProjects")
    permission_mode: str = "auto-edit"
    role_notes: str = ""
    model_tier: str = "baymax-pro-35b"
    model_id: str = "baymax_v1_35b"
    api_base_url: str = "http://127.0.0.1:8000"
    ram_profile: str = "baymax"
    local_model_path: str = ""
    os_label: str = ""
    cpu_label: str = ""
    ram_total_gib: float = 0.0
    isa_label: str = ""
    gpu_label: str = "None (CPU)"
    onboarded: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class HostHardware:
    """Cross-platform host hardware summary used for onboarding and speed estimates."""

    os_label: str
    cpu_label: str
    cores: int
    p_cores: int
    e_cores: int
    isa_label: str
    ram_total_gib: float
    ram_avail_gib: float
    disk_free_gib: float
    gpu_label: str
    gpu_vram_gib: float
    dev_tools: dict[str, bool]


@dataclass(frozen=True)
class ModelSpeedEstimate:
    """Estimated memory footprint and throughput for one Baymax model tier."""

    tier: str
    label: str
    model_id: str
    ram_profile: str
    ram_needed_gib: float
    min_host_ram_gib: float
    download_gb: float
    decode_tok_s: tuple[float, float]
    prefill_tok_s: tuple[float, float]
    fits: bool
    recommended: bool
    note: str
    hf_repo: str = ""
    hf_url: str = ""


_TIER_SPECS: tuple[dict[str, Any], ...] = (
    {
        "tier": "baymax-micro-4b",
        "label": "Baymax Micro 4B",
        "model_id": "baymax_micro_4b",
        "ram_profile": "lean",
        "ram_needed_gib": 3.2,
        "min_host_ram_gib": 6.0,
        "download_gb": 2.6,
        "base_decode": 16.0,
        "base_prefill": 110.0,
        "note": "Fastest startup; great for 8 GiB laptops & quick edits",
        "hf_repo": "https://huggingface.co/mradermacher/Huihui-Qwen3.5-4B-abliterated-GGUF",
        "hf_url": "https://huggingface.co/mradermacher/Huihui-Qwen3.5-4B-abliterated-GGUF/resolve/main/Huihui-Qwen3.5-4B-abliterated.IQ4_XS.gguf",
    },
    {
        "tier": "baymax-balanced-9b",
        "label": "Baymax Balanced 9B",
        "model_id": "baymax_balanced_9b",
        "ram_profile": "balanced",
        "ram_needed_gib": 6.8,
        "min_host_ram_gib": 10.0,
        "download_gb": 5.8,
        "base_decode": 9.5,
        "base_prefill": 68.0,
        "note": "Strong reasoning & code quality on 10–14 GiB machines",
        "hf_repo": "https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-UD-GGUF",
        "hf_url": "https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-UD-GGUF/resolve/main/UD-Q2_K_XL/Qwen4-35B-A3B-abliterated-UD-Q2_K_XL-00001-of-00002.gguf",
    },
    {
        "tier": "baymax-pro-35b",
        "label": "Baymax v1 35B MoE",
        "model_id": "baymax_v1_35b",
        "ram_profile": "baymax",
        "ram_needed_gib": 11.8,
        "min_host_ram_gib": 14.0,
        "download_gb": 10.5,
        "base_decode": 7.5,
        "base_prefill": 48.0,
        "note": "Flagship Baymax Engine MoE (best quality on 14+ GiB RAM)",
        "hf_repo": "https://huggingface.co/llmfan46/Qwen3.6-35B-A3B-uncensored-heretic-Native-MTP-Preserved-GGUF",
        "hf_url": "https://huggingface.co/llmfan46/Qwen3.6-35B-A3B-uncensored-heretic-Native-MTP-Preserved-GGUF/resolve/main/Qwen3.6-35B-A3B-uncensored-heretic-Native-MTP-Preserved-Q4_K_M.gguf",
    },
    {
        "tier": "custom-endpoint",
        "label": "Custom OpenAI Endpoint",
        "model_id": "baymax_v1_35b",
        "ram_profile": "baymax",
        "ram_needed_gib": 0.0,
        "min_host_ram_gib": 0.0,
        "download_gb": 0.0,
        "base_decode": 0.0,
        "base_prefill": 0.0,
        "note": "Connect any local/remote http://.../v1 server (Ollama, vLLM, LM Studio)",
        "hf_repo": "",
        "hf_url": "",
    },
)


def _profile_path(state_root: Path) -> Path:
    return state_root / "profile.json"


def load_user_profile(state_root: Path) -> UserProfile:
    p = _profile_path(state_root)
    if not p.is_file():
        return UserProfile()
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return UserProfile()
        allowed = set(UserProfile.__dataclass_fields__.keys())
        filtered = {k: v for k, v in raw.items() if k in allowed}
        return UserProfile(**filtered)
    except (OSError, ValueError, TypeError):
        return UserProfile()


def save_user_profile(state_root: Path, profile: UserProfile) -> Path:
    state_root.mkdir(parents=True, exist_ok=True)
    out = _profile_path(state_root)
    out.write_text(json.dumps(profile.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out


def _detect_os_label() -> str:
    os_release = Path("/etc/os-release")
    if os_release.is_file():
        try:
            for ln in os_release.read_text(encoding="utf-8", errors="replace").splitlines():
                if ln.startswith("PRETTY_NAME="):
                    return ln.split("=", 1)[1].strip().strip('"')
        except OSError:
            pass
    return f"{platform.system()} {platform.release()}".strip()


def _detect_gpu() -> tuple[str, float]:
    if shutil.which("nvidia-smi"):
        try:
            proc = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                first = proc.stdout.strip().splitlines()[0]
                parts = [x.strip() for x in first.split(",")]
                if len(parts) >= 2:
                    vram_gib = round(float(parts[1]) / 1024.0, 1)
                    return f"{parts[0]} ({vram_gib:.1f} GiB VRAM)", vram_gib
                return parts[0], 0.0
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
    if platform.system() == "Darwin" and platform.machine().lower() in ("arm64", "aarch64"):
        return "Apple Silicon Metal", 0.0
    return "None (CPU)", 0.0


def detect_host_hardware() -> HostHardware:
    """Detect OS, CPU topology, SIMD ISA, GPU, RAM, disk, and common dev tools."""
    os_label = _detect_os_label()
    gpu_label, gpu_vram = _detect_gpu()
    cores = os.cpu_count() or 1
    p_cores = cores
    e_cores = 0
    cpu_label = platform.processor() or platform.machine() or "CPU"
    isa_label = "NEON" if platform.machine().lower() in ("arm64", "aarch64") else "Generic"
    ram_total = 0.0
    ram_avail = 0.0

    try:
        from .hardware import discover_topology

        topo = discover_topology()
        cpu_label = topo.cpu_model or cpu_label
        p_cores = topo.p_core_count
        e_cores = topo.e_core_count
        ram_total = round(topo.mem_total_gib, 1)
        ram_avail = round(topo.mem_avail_gib, 1)
        if topo.has_avx_vnni:
            isa_label = "AVX-VNNI"
        elif topo.has_avx2:
            isa_label = "AVX2"
    except Exception:
        pass

    if ram_total <= 0.0 and Path("/proc/meminfo").is_file():
        try:
            for ln in Path("/proc/meminfo").read_text(encoding="utf-8", errors="replace").splitlines():
                if ln.startswith("MemTotal:"):
                    ram_total = round(int(ln.split()[1]) / (1024 * 1024), 1)
                elif ln.startswith("MemAvailable:"):
                    ram_avail = round(int(ln.split()[1]) / (1024 * 1024), 1)
        except (OSError, ValueError):
            pass

    if Path("/proc/cpuinfo").is_file() and isa_label in ("Generic", "AVX2"):
        try:
            flags = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace")
            if "avx512" in flags.lower():
                isa_label = "AVX-512"
            elif "avx_vnni" in flags.lower():
                isa_label = "AVX-VNNI"
            elif "avx2" in flags.lower():
                isa_label = "AVX2"
        except OSError:
            pass

    try:
        usage = shutil.disk_usage(Path.home())
        disk_free = round(usage.free / (1024**3), 1)
    except OSError:
        disk_free = 0.0

    tools = {t: bool(shutil.which(t)) for t in ("python3", "git", "node", "java", "gradle", "podman", "docker", "adb")}
    return HostHardware(
        os_label=os_label,
        cpu_label=cpu_label,
        cores=cores,
        p_cores=p_cores,
        e_cores=e_cores,
        isa_label=isa_label,
        ram_total_gib=ram_total,
        ram_avail_gib=ram_avail,
        disk_free_gib=disk_free,
        gpu_label=gpu_label,
        gpu_vram_gib=gpu_vram,
        dev_tools=tools,
    )


def estimate_model_speeds(hw: HostHardware) -> list[ModelSpeedEstimate]:
    """Estimate realistic decode & prefill tok/s for each Baymax tier on the given hardware."""
    if hw.ram_total_gib >= 14.0:
        rec_tier = "baymax-pro-35b"
    elif hw.ram_total_gib >= 10.0:
        rec_tier = "baymax-balanced-9b"
    else:
        rec_tier = "baymax-micro-4b"

    isa_mult = {
        "AVX-512": 1.35,
        "AVX-VNNI": 1.25,
        "NEON": 1.30,
        "AVX2": 1.0,
    }.get(hw.isa_label, 0.72)
    core_mult = max(0.7, min(1.8, (hw.p_cores / 4.0) ** 0.55))
    gpu_mult = 1.0
    if hw.gpu_vram_gib >= 12.0:
        gpu_mult = 4.2
    elif hw.gpu_vram_gib >= 6.0:
        gpu_mult = 2.6
    elif "Apple Silicon" in hw.gpu_label:
        gpu_mult = 2.2

    out: list[ModelSpeedEstimate] = []
    for spec in _TIER_SPECS:
        tier = str(spec["tier"])
        if tier == "custom-endpoint":
            out.append(
                ModelSpeedEstimate(
                    tier=tier,
                    label=str(spec["label"]),
                    model_id=str(spec["model_id"]),
                    ram_profile=str(spec["ram_profile"]),
                    ram_needed_gib=0.0,
                    min_host_ram_gib=0.0,
                    download_gb=0.0,
                    decode_tok_s=(0.0, 0.0),
                    prefill_tok_s=(0.0, 0.0),
                    fits=True,
                    recommended=False,
                    note=str(spec["note"]),
                )
            )
            continue
        min_ram = float(spec["min_host_ram_gib"])
        fits = hw.ram_total_gib <= 0.0 or hw.ram_total_gib >= min_ram
        total_mult = isa_mult * core_mult * gpu_mult
        if tier == "baymax-pro-35b" and hw.gpu_vram_gib < 12.0:
            # MoE runs heavily on CPU + RAM bandwidth; keep estimate grounded.
            total_mult = min(total_mult, 2.2)
        d_mid = float(spec["base_decode"]) * total_mult
        p_mid = float(spec["base_prefill"]) * total_mult
        out.append(
            ModelSpeedEstimate(
                tier=tier,
                label=str(spec["label"]),
                model_id=str(spec["model_id"]),
                ram_profile=str(spec["ram_profile"]),
                ram_needed_gib=float(spec["ram_needed_gib"]),
                min_host_ram_gib=min_ram,
                download_gb=float(spec["download_gb"]),
                decode_tok_s=(round(max(1.0, d_mid * 0.85), 1), round(max(1.5, d_mid * 1.2), 1)),
                prefill_tok_s=(round(max(5.0, p_mid * 0.8), 1), round(max(8.0, p_mid * 1.2), 1)),
                fits=fits,
                recommended=(tier == rec_tier),
                note=str(spec["note"]),
                hf_repo=str(spec.get("hf_repo") or ""),
                hf_url=str(spec.get("hf_url") or ""),
            )
        )
    return out


def render_hardware_and_speed_table(hw: HostHardware, estimates: list[ModelSpeedEstimate], console: Console) -> None:
    """Render welcome header, detected hardware summary, and estimated model speeds table."""
    hdr = Text()
    hdr.append(f"{BAYMAX_CREATOR_TAG}\n", style=f"bold {ACCENT_HEX}")
    hdr.append(f"Version {BAYMAX_VERSION}  ·  First-Run Onboarding & Hardware Speed Estimator\n", style="#e6edf3")
    core_bit = f"{hw.p_cores}P+{hw.e_cores}E" if hw.e_cores else f"{hw.cores} cores"
    hdr.append(
        f"OS: {hw.os_label}  ·  CPU: {hw.cpu_label} ({core_bit}, {hw.isa_label})\n",
        style=MUTED_HEX,
    )
    hdr.append(
        f"RAM: {hw.ram_total_gib:.1f} GiB ({hw.ram_avail_gib:.1f} GiB free)  ·  "
        f"Disk: {hw.disk_free_gib:.1f} GiB free  ·  GPU: {hw.gpu_label}",
        style=MUTED_HEX,
    )
    present_tools = [k for k, ok in hw.dev_tools.items() if ok]
    if present_tools:
        hdr.append(f"\nDetected tools: {', '.join(present_tools)}", style=MUTED_HEX)
    console.print(Panel(hdr, border_style=ACCENT_HEX, padding=(0, 2)))

    tbl = Table(title="Baymax Model Tiers & Estimated Speeds (for this machine)", border_style=ACCENT_HEX, header_style=f"bold {ACCENT_HEX}")
    tbl.add_column("#", justify="right", width=2)
    tbl.add_column("Tier")
    tbl.add_column("RAM", justify="right")
    tbl.add_column("Download", justify="right")
    tbl.add_column("Est. Decode", justify="right")
    tbl.add_column("Est. Prefill", justify="right")
    tbl.add_column("Fit")

    for idx, est in enumerate(estimates, 1):
        if est.tier == "custom-endpoint":
            ram_s = "0 GiB"
            dl_s = "—"
            dec_s = "server"
            pre_s = "server"
            fit_s = "[cyan]remote/local API[/]"
        else:
            ram_s = f"{est.ram_needed_gib:.1f} GiB"
            dl_s = f"{est.download_gb:.1f} GB"
            dec_s = f"{est.decode_tok_s[0]:.0f}–{est.decode_tok_s[1]:.0f} tok/s"
            pre_s = f"{est.prefill_tok_s[0]:.0f}–{est.prefill_tok_s[1]:.0f} tok/s"
            if est.recommended:
                fit_s = "[bold green]★ Recommended[/]"
            elif est.fits:
                fit_s = "[green]Fits[/]"
            else:
                fit_s = f"[red]Needs {est.min_host_ram_gib:.0f}+ GiB[/]"
        tbl.add_row(str(idx), est.label, ram_s, dl_s, dec_s, pre_s, fit_s)
    console.print(tbl)


def _download_model_with_progress(url: str, dest: Path, console: Console) -> bool:
    """Resumable HTTP download with a live Rich progress bar."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    existing = dest.stat().st_size if dest.is_file() else 0
    headers = {"Range": f"bytes={existing}-"} if existing > 0 else {}
    try:
        with httpx.stream("GET", url, headers=headers, follow_redirects=True, timeout=60.0) as resp:
            if resp.status_code not in (200, 206):
                console.print(f"[red]Download failed (HTTP {resp.status_code})[/]")
                return False
            mode = "ab" if resp.status_code == 206 and existing > 0 else "wb"
            total_hdr = int(resp.headers.get("content-length") or 0)
            total = (existing + total_hdr) if mode == "ab" and total_hdr else (total_hdr or None)
            with Progress(
                TextColumn("[bold]{task.description}[/]"),
                BarColumn(),
                DownloadColumn(),
                TransferSpeedColumn(),
                console=console,
            ) as progress:
                task_id = progress.add_task(dest.name, total=total, completed=existing if mode == "ab" else 0)
                with dest.open(mode) as fh:
                    for chunk in resp.iter_bytes(chunk_size=1024 * 256):
                        if chunk:
                            fh.write(chunk)
                            progress.update(task_id, advance=len(chunk))
        return True
    except Exception as exc:
        console.print(f"[red]Download error: {exc}[/]")
        return False


def _probe_endpoint(base_url: str) -> tuple[bool, str]:
    clean = base_url.rstrip("/")
    for path in ("/health", "/v1/models"):
        try:
            resp = httpx.get(clean + path, timeout=3.0)
            if resp.status_code < 400:
                return True, f"reachable ({path}, HTTP {resp.status_code})"
        except Exception:
            continue
    return False, "unreachable (start server later or check URL)"


def run_onboarding_wizard(
    state_root: Path,
    *,
    console: Console | None = None,
    input_fn: Callable[[str], str] | None = None,
    hw: HostHardware | None = None,
) -> UserProfile:
    """Run the 5-step interactive Baymax onboarding, model & speed estimator wizard."""
    con = console or Console()
    ask = input_fn or input
    host = hw or detect_host_hardware()
    estimates = estimate_model_speeds(host)
    render_hardware_and_speed_table(host, estimates, con)

    existing = load_user_profile(state_root)
    default_name = existing.user_name or getpass.getuser().replace("_", " ").replace("-", " ").title() or "Developer"
    con.print("\n[bold]Quick 5-Step Setup[/] (press Enter to accept defaults)\n")

    # Step 1: Name
    raw_name = ask(f"1/5 Your name [{default_name}]: ").strip()
    user_name = raw_name or default_name

    # Step 2: Projects directory
    default_proj = existing.projects_dir or str(Path.home() / "BaymaxProjects")
    raw_proj = ask(f"2/5 Default projects folder [{default_proj}]: ").strip()
    projects_dir = str(Path(raw_proj or default_proj).expanduser())

    # Step 3: Permission mode
    mode_map = {"1": "ask", "2": "auto-edit", "3": "yolo", "ask": "ask", "auto-edit": "auto-edit", "yolo": "yolo"}
    raw_mode = ask("3/5 Permission mode — 1: ask · 2: auto-edit (recommended) · 3: yolo [2]: ").strip().lower()
    perm_mode = mode_map.get(raw_mode or "2", "auto-edit")

    # Step 4: Role / work-style notes
    raw_role = ask("4/5 Role & preferences (optional, e.g. 'Android/Python dev, concise'): ").strip()
    role_notes = raw_role or existing.role_notes

    # Step 5: Model onboarding
    rec_idx = next((i for i, e in enumerate(estimates, 1) if e.recommended), 1)
    raw_tier = ask(f"5/5 Choose model tier [1-{len(estimates)}, default {rec_idx}]: ").strip()
    try:
        chosen_idx = max(1, min(len(estimates), int(raw_tier))) if raw_tier else rec_idx
    except ValueError:
        chosen_idx = rec_idx
    chosen = estimates[chosen_idx - 1]

    api_base_url = existing.api_base_url or "http://127.0.0.1:8000"
    model_id = chosen.model_id
    local_model_path = existing.local_model_path

    if chosen.tier == "custom-endpoint":
        raw_url = ask(f"    Endpoint base URL [{api_base_url}]: ").strip()
        api_base_url = (raw_url or api_base_url).rstrip("/")
        raw_mid = ask(f"    Model ID [{model_id}]: ").strip()
        model_id = raw_mid or model_id
        if input_fn is None:
            ok, msg = _probe_endpoint(api_base_url)
            con.print(f"    [{'green' if ok else 'yellow'}]Endpoint check:[/] {msg}")
    else:
        if chosen.hf_repo:
            con.print(f"    [cyan]Hugging Face repo:[/] {chosen.hf_repo}")
        while True:
            raw_src = ask("    Download from Hugging Face now? [y] download / paste local .gguf path / [Enter] skip: ").strip()
            if not raw_src:
                break
            if raw_src.lower() in ("y", "yes") and chosen.hf_url:
                dest = Path.cwd() / "models" / Path(chosen.hf_url.split("?", 1)[0]).name
                if _download_model_with_progress(chosen.hf_url, dest, con):
                    local_model_path = str(dest.resolve())
                break
            if raw_src.startswith(("http://", "https://")):
                dest = Path.cwd() / "models" / Path(raw_src.split("?", 1)[0]).name
                if _download_model_with_progress(raw_src, dest, con):
                    local_model_path = str(dest.resolve())
                break
            cand = Path(raw_src).expanduser()
            if cand.is_file() and cand.suffix.lower() == ".gguf":
                local_model_path = str(cand.resolve())
                break
            con.print(f"    [yellow]'{raw_src}' is not 'y', a URL, or an existing .gguf file. Type 'y' to download or press Enter to skip.[/]")

    profile = UserProfile(
        user_name=user_name,
        projects_dir=projects_dir,
        permission_mode=perm_mode,
        role_notes=role_notes,
        model_tier=chosen.tier,
        model_id=model_id,
        api_base_url=api_base_url,
        ram_profile=chosen.ram_profile,
        local_model_path=local_model_path,
        os_label=host.os_label,
        cpu_label=host.cpu_label,
        ram_total_gib=host.ram_total_gib,
        isa_label=host.isa_label,
        gpu_label=host.gpu_label,
        onboarded=True,
    )
    saved_to = save_user_profile(state_root, profile)
    try:
        from .workspaces import save_projects_root

        save_projects_root(state_root, Path(projects_dir))
    except Exception:
        pass

    speed_note = (
        f"~{chosen.decode_tok_s[0]:.0f}–{chosen.decode_tok_s[1]:.0f} tok/s decode · "
        f"~{chosen.prefill_tok_s[0]:.0f}–{chosen.prefill_tok_s[1]:.0f} tok/s prefill"
        if chosen.tier != "custom-endpoint"
        else f"endpoint: {api_base_url}"
    )
    con.print(
        Panel(
            f"[bold green]Setup complete![/]\n"
            f"Welcome, [bold]{user_name}[/] · Saved to `{saved_to}`\n"
            f"Tier: [bold]{chosen.label}[/] ({speed_note}) · Mode: [bold]{perm_mode}[/]\n"
            f"Projects: `{projects_dir}`\n"
            f"Re-run anytime with `/setup` or `baymax setup`.",
            title=BAYMAX_CREATOR_TAG,
            border_style=ACCENT_HEX,
        )
    )
    return profile
