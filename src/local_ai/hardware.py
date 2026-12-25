"""Hardware topology discovery and P-core / E-core affinity helpers for Linux."""

from __future__ import annotations

import os
import re
import shlex
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REQUIRED_BUILD_COMMANDS: tuple[tuple[str, str], ...] = (
    ("gcc", "gcc"),
    ("make", "make"),
    ("glslc", "glslc"),
)


def parse_cpu_list(raw: str) -> tuple[int, ...]:
    """Parse a Linux sysfs CPU list like '0-7' or '0,2,4-6' into sorted unique IDs."""
    cpus: set[int] = set()
    for part in raw.strip().split(","):
        token = part.strip()
        if not token:
            continue
        if "-" in token:
            start_s, end_s = token.split("-", 1)
            start_i, end_i = int(start_s), int(end_s)
            if end_i < start_i:
                start_i, end_i = end_i, start_i
            cpus.update(range(start_i, end_i + 1))
        else:
            cpus.add(int(token))
    return tuple(sorted(cpus))


def format_cpu_list(cpus: tuple[int, ...] | list[int] | set[int]) -> str:
    """Format sorted CPU IDs concisely (e.g. (8, 9, 10, 11) -> '8-11')."""
    ordered = sorted(set(cpus))
    if not ordered:
        return ""
    ranges: list[str] = []
    start = prev = ordered[0]
    for cpu in ordered[1:]:
        if cpu == prev + 1:
            prev = cpu
        else:
            ranges.append(f"{start}-{prev}" if start != prev else f"{start}")
            start = prev = cpu
    ranges.append(f"{start}-{prev}" if start != prev else f"{start}")
    return ",".join(ranges)


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return ""


@dataclass(frozen=True)
class HardwareTopology:
    """Snapshot of CPU topology, ISA features, memory, power state, and build tools."""

    cpu_model: str
    p_core_cpus: tuple[int, ...]
    e_core_cpus: tuple[int, ...]
    p_core_places: tuple[tuple[int, ...], ...]
    has_avx_vnni: bool
    has_avx2: bool
    has_fma: bool
    platform_profile: str
    no_turbo: int | None
    mem_total_gib: float
    mem_avail_gib: float
    nvme_model: str
    compiler_tools: dict[str, bool]

    @property
    def is_hybrid(self) -> bool:
        return bool(self.p_core_cpus and self.e_core_cpus)

    @property
    def p_core_count(self) -> int:
        if self.p_core_places:
            return len(self.p_core_places)
        if self.p_core_cpus:
            return len(self.p_core_cpus)
        return os.cpu_count() or 1

    @property
    def e_core_count(self) -> int:
        return len(self.e_core_cpus)

    @property
    def p_core_range(self) -> str:
        return format_cpu_list(self.p_core_cpus)

    @property
    def e_core_range(self) -> str:
        return format_cpu_list(self.e_core_cpus)

    @property
    def omp_places_spec(self) -> str:
        """Explicit libgomp OMP_PLACES list mapping one thread per physical P-core."""
        if not self.p_core_places:
            return "cores"
        return ",".join("{" + ",".join(str(c) for c in place) + "}" for place in self.p_core_places)

    @property
    def native_build_ready(self) -> bool:
        return bool(self.compiler_tools.get("gcc") and self.compiler_tools.get("make"))

    @property
    def missing_dnf_packages(self) -> list[str]:
        missing: list[str] = []
        if not self.compiler_tools.get("gcc"):
            missing.append("gcc")
        if not self.compiler_tools.get("make"):
            missing.append("make")
        if not self.compiler_tools.get("vulkan_header"):
            missing.append("vulkan-loader-devel")
        if not self.compiler_tools.get("glslc"):
            missing.append("glslc")
        return missing

    def summary_lines(self) -> list[str]:
        p_desc = (
            f"{self.p_core_count}P ({len(self.p_core_cpus)} threads, CPUs {self.p_core_range})"
            if self.p_core_cpus
            else f"{self.p_core_count} compute threads"
        )
        e_desc = f"{self.e_core_count}E (CPUs {self.e_core_range})" if self.e_core_cpus else "none"
        isa = ", ".join(
            flag
            for flag, ok in (
                ("AVX-VNNI", self.has_avx_vnni),
                ("AVX2", self.has_avx2),
                ("FMA", self.has_fma),
            )
            if ok
        ) or "baseline"
        turbo = "enabled" if self.no_turbo == 0 else ("disabled" if self.no_turbo == 1 else "unknown")
        lines = [
            f"CPU: {self.cpu_model}",
            f"Topology: {p_desc} + {e_desc} | OMP_PLACES={self.omp_places_spec}",
            f"ISA: {isa}",
            f"Power: profile={self.platform_profile} | turbo={turbo}",
            f"Memory: {self.mem_avail_gib:.1f} GiB available / {self.mem_total_gib:.1f} GiB total",
        ]
        if self.nvme_model:
            lines.append(f"Storage: {self.nvme_model}")
        build_state = "ready (gcc + make present)" if self.native_build_ready else (
            f"missing: {', '.join(self.missing_dnf_packages)}"
        )
        lines.append(f"Native C toolchain: {build_state}")
        return lines


def _discover_p_core_places(p_cpus: tuple[int, ...], sysfs_root: Path) -> tuple[tuple[int, ...], ...]:
    """Group P-core logical CPUs by physical sibling group in ascending order."""
    if not p_cpus:
        return ()
    p_set = set(p_cpus)
    seen: set[int] = set()
    places: list[tuple[int, ...]] = []
    cpu_base = sysfs_root / "devices" / "system" / "cpu"
    for cpu in p_cpus:
        if cpu in seen:
            continue
        sib_raw = _read_text(cpu_base / f"cpu{cpu}" / "topology" / "thread_siblings_list")
        sibs = tuple(c for c in parse_cpu_list(sib_raw) if c in p_set) if sib_raw else (cpu,)
        if not sibs:
            sibs = (cpu,)
        seen.update(sibs)
        places.append(sibs)
    return tuple(places)


def _parse_cpuinfo(proc_root: Path) -> tuple[str, set[str]]:
    raw = _read_text(proc_root / "cpuinfo")
    model = "Unknown CPU"
    flags: set[str] = set()
    for line in raw.splitlines():
        if line.startswith("model name") and ":" in line and model == "Unknown CPU":
            model = line.split(":", 1)[1].strip()
        elif line.startswith("flags") and ":" in line and not flags:
            flags.update(line.split(":", 1)[1].strip().split())
    return model, flags


def _parse_meminfo(proc_root: Path) -> tuple[float, float]:
    raw = _read_text(proc_root / "meminfo")
    kb: dict[str, int] = {}
    for line in raw.splitlines():
        if ":" not in line:
            continue
        key, rest = line.split(":", 1)
        parts = rest.strip().split()
        if parts and parts[0].isdigit():
            kb[key.strip()] = int(parts[0])
    total_gib = kb.get("MemTotal", 0) / (1024 * 1024)
    avail_gib = kb.get("MemAvailable", 0) / (1024 * 1024)
    return total_gib, avail_gib


def discover_topology(
    *,
    sysfs_root: Path = Path("/sys"),
    proc_root: Path = Path("/proc"),
    vulkan_header_path: Path = Path("/usr/include/vulkan/vulkan.h"),
) -> HardwareTopology:
    """Inspect Linux sysfs and /proc to discover hybrid P/E core layout and capabilities."""
    p_cpus = parse_cpu_list(_read_text(sysfs_root / "devices" / "cpu_core" / "cpus"))
    e_cpus = parse_cpu_list(_read_text(sysfs_root / "devices" / "cpu_atom" / "cpus"))

    if not p_cpus:
        online = parse_cpu_list(_read_text(sysfs_root / "devices" / "system" / "cpu" / "online"))
        p_cpus = online or tuple(range(os.cpu_count() or 1))

    p_places = _discover_p_core_places(p_cpus, sysfs_root)
    cpu_model, flags = _parse_cpuinfo(proc_root)
    mem_total_gib, mem_avail_gib = _parse_meminfo(proc_root)

    platform_profile = _read_text(sysfs_root / "firmware" / "acpi" / "platform_profile") or "unknown"
    no_turbo_raw = _read_text(sysfs_root / "devices" / "system" / "cpu" / "intel_pstate" / "no_turbo")
    no_turbo = int(no_turbo_raw) if no_turbo_raw.isdigit() else None
    nvme_model = _read_text(sysfs_root / "block" / "nvme0n1" / "device" / "model")

    compiler_tools = {cmd: (shutil.which(cmd) is not None) for cmd, _ in REQUIRED_BUILD_COMMANDS}
    compiler_tools["vulkan_header"] = vulkan_header_path.is_file()

    return HardwareTopology(
        cpu_model=cpu_model,
        p_core_cpus=p_cpus,
        e_core_cpus=e_cpus,
        p_core_places=p_places,
        has_avx_vnni=("avx_vnni" in flags),
        has_avx2=("avx2" in flags),
        has_fma=("fma" in flags),
        platform_profile=platform_profile,
        no_turbo=no_turbo,
        mem_total_gib=mem_total_gib,
        mem_avail_gib=mem_avail_gib,
        nvme_model=nvme_model,
        compiler_tools=compiler_tools,
    )


def pin_process_to_cpus(cpus: tuple[int, ...] | list[int] | set[int]) -> bool:
    """Pin the calling process/thread to `cpus` via sched_setaffinity. Best effort."""
    if not cpus or not hasattr(os, "sched_setaffinity"):
        return False
    try:
        os.sched_setaffinity(0, set(cpus))
        return True
    except OSError:
        return False


def install_desktop_entry(
    *,
    shortcut: str | None = None,
    gui: bool = False,
    applications_dir: Path | None = None,
    config_dir: Path | None = None,
    launcher_bin: Path | None = None,
    terminal_bin: str | None = None,
) -> dict[str, Any]:
    """Install `~/.local/share/applications/baymax.desktop` and optionally bind a KDE global shortcut."""
    is_live = applications_dir is None and config_dir is None
    app_dir = (applications_dir or (Path.home() / ".local" / "share" / "applications")).expanduser()
    cfg_dir = (config_dir or (Path.home() / ".config")).expanduser()
    app_dir.mkdir(parents=True, exist_ok=True)
    desktop_path = app_dir / "baymax.desktop"

    baymax_exec = str(launcher_bin or shutil.which("baymax") or (Path.home() / ".local" / "bin" / "baymax"))
    term = terminal_bin or shutil.which("konsole") or "/usr/bin/konsole"

    raw_key = (shortcut or "").strip()
    if raw_key.lower() == "copilot":
        # Hardware laptop Copilot keys emit Meta+Shift+F23 (KDE 6.18+ native) or Meta+Shift+Touchpad Off.
        key_list = ["Meta+Shift+F23", "Meta+Shift+Touchpad Off"]
    elif raw_key:
        normalized = raw_key.replace("\\t", "\t")
        key_list = [p.strip() for p in re.split(r"[\t,]+", normalized) if p.strip()]
    else:
        key_list = []

    exec_line = f"{baymax_exec} gui" if gui else f"{term} -e {baymax_exec} --resume"
    comment = "Baymax local 12.5 GiB AI desktop assistant" if gui else "Baymax local 12.5 GiB AI terminal assistant"
    kde_shortcuts_line = f"X-KDE-Shortcuts={','.join(key_list)}\n" if key_list else ""
    entry_text = (
        "[Desktop Entry]\n"
        "Type=Application\n"
        "Name=Baymax\n"
        f"Comment={comment}\n"
        f"Exec={exec_line}\n"
        "Icon=utilities-terminal\n"
        "Terminal=false\n"
        "Categories=Development;Utility;\n"
        "StartupNotify=true\n"
        f"{kde_shortcuts_line}"
    )
    desktop_path.write_text(entry_text, encoding="utf-8")
    try:
        desktop_path.chmod(0o755)
    except OSError:
        pass

    if is_live and shutil.which("update-desktop-database"):
        try:
            subprocess.run(["update-desktop-database", str(app_dir)], check=False, capture_output=True, timeout=5)
        except (OSError, subprocess.SubprocessError):
            pass

    shortcut_applied: str | None = None
    shortcut_file: Path | None = None
    if key_list:
        cfg_dir.mkdir(parents=True, exist_ok=True)
        shortcut_file = cfg_dir / "kglobalshortcutsrc"
        tab_keys = "\t".join(key_list)
        val = f"{tab_keys},none,Baymax"
        kwrite = shutil.which("kwriteconfig6")
        wrote = False
        if kwrite:
            try:
                proc = subprocess.run(
                    [
                        kwrite,
                        "--file",
                        str(shortcut_file),
                        "--group",
                        "services",
                        "--group",
                        "baymax.desktop",
                        "--key",
                        "_launch",
                        val,
                    ],
                    check=False,
                    capture_output=True,
                    timeout=5,
                )
                wrote = proc.returncode == 0
            except (OSError, subprocess.SubprocessError):
                wrote = False
        if not wrote:
            existing = shortcut_file.read_text(encoding="utf-8", errors="replace") if shortcut_file.is_file() else ""
            header = "[services][baymax.desktop]"
            if header not in existing:
                sep = "\n\n" if existing and not existing.endswith("\n\n") else ""
                existing = f"{existing}{sep}{header}\n_launch={val}\n"
            else:
                lines = []
                in_sec = False
                replaced = False
                for ln in existing.splitlines():
                    if ln.strip().startswith("["):
                        if in_sec and not replaced:
                            lines.append(f"_launch={val}")
                            replaced = True
                        in_sec = ln.strip() == header
                    elif in_sec and ln.startswith("_launch="):
                        ln = f"_launch={val}"
                        replaced = True
                    lines.append(ln)
                if in_sec and not replaced:
                    lines.append(f"_launch={val}")
                existing = "\n".join(lines) + "\n"
            shortcut_file.write_text(existing, encoding="utf-8")
        shortcut_applied = ", ".join(key_list)
        if is_live and shutil.which("kbuildsycoca6"):
            try:
                subprocess.run(["kbuildsycoca6"], check=False, capture_output=True, timeout=8)
            except (OSError, subprocess.SubprocessError):
                pass

    return {
        "ok": True,
        "desktop_path": str(desktop_path),
        "exec": exec_line,
        "gui": gui,
        "shortcut": shortcut_applied,
        "shortcut_keys": key_list,
        "shortcut_config": str(shortcut_file) if shortcut_file else None,
    }


def check_voice_capabilities() -> dict[str, Any]:
    """Check whether local audio capture (`pw-record`/`arecord`) and STT backend are available."""
    recorder = shutil.which("pw-record") or shutil.which("arecord")
    stt_cmd = os.environ.get("BAYMAX_STT_CMD", "").strip()
    stt_ready = bool(stt_cmd)
    if not stt_ready and shutil.which("whisper-cli"):
        model_hint = os.environ.get("WHISPER_MODEL", "").strip()
        if model_hint and Path(model_hint).is_file():
            stt_cmd = f"whisper-cli -m {shlex.quote(model_hint)} --no-timestamps -f {{wav}}"
            stt_ready = True
    return {
        "recorder": recorder,
        "stt_cmd": stt_cmd or None,
        "ready": bool(recorder and stt_ready),
    }


def voice_record_and_transcribe(seconds: float = 5.0) -> dict[str, Any]:
    """Record a short mono WAV clip via `pw-record`/`arecord` and transcribe using `BAYMAX_STT_CMD`."""
    caps = check_voice_capabilities()
    rec = caps.get("recorder")
    stt_cmd = caps.get("stt_cmd")
    if not rec:
        return {"ok": False, "error": "No Linux audio recorder found (`pw-record` or `arecord`)."}
    if not stt_cmd:
        return {
            "ok": False,
            "needs_stt": True,
            "recorder": rec,
            "error": (
                "No local STT backend configured. Install whisper.cpp (`whisper-cli`) + a ggml model "
                "or set `BAYMAX_STT_CMD='whisper-cli -m /path/to/ggml-base.en.bin --no-timestamps -f {wav}'`."
            ),
        }

    dur = max(2.0, min(30.0, float(seconds)))
    fd, raw_wav = tempfile.mkstemp(prefix="baymax_voice_", suffix=".wav")
    os.close(fd)
    wav_path = Path(raw_wav)
    try:
        if Path(rec).name == "pw-record":
            rec_argv = ["timeout", f"{dur:.1f}s", rec, "--rate=16000", "--channels=1", str(wav_path)]
            allowed_rcs = {0, 124}
        else:
            rec_argv = [rec, "-f", "S16_LE", "-r", "16000", "-c", "1", "-d", str(int(round(dur))), str(wav_path)]
            allowed_rcs = {0}
        rec_proc = subprocess.run(rec_argv, check=False, capture_output=True, text=True, timeout=dur + 5.0)
        if rec_proc.returncode not in allowed_rcs or not wav_path.is_file() or wav_path.stat().st_size < 512:
            return {"ok": False, "error": (rec_proc.stderr or "Audio capture failed.").strip()}

        parts = shlex.split(stt_cmd)
        if any("{wav}" in p for p in parts):
            stt_argv = [p.replace("{wav}", str(wav_path)) for p in parts]
        else:
            stt_argv = parts + [str(wav_path)]
        stt_proc = subprocess.run(stt_argv, check=False, capture_output=True, text=True, timeout=60.0)
        if stt_proc.returncode != 0:
            return {"ok": False, "error": (stt_proc.stderr or stt_proc.stdout or "STT command failed.").strip()}
        transcript = " ".join((stt_proc.stdout or "").split()).strip()
        if not transcript:
            return {"ok": False, "error": "STT returned an empty transcript."}
        return {"ok": True, "text": transcript, "recorder": rec}
    except (OSError, subprocess.SubprocessError) as exc:
        return {"ok": False, "error": str(exc)}
    finally:
        try:
            wav_path.unlink(missing_ok=True)
        except OSError:
            pass
