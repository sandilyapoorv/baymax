"""Hardware topology discovery and P-core / E-core affinity helpers for Linux."""

from __future__ import annotations

import os
import platform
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
    os_name: str = "linux"
    arch: str = "x86_64"
    has_neon: bool = False
    has_arm_dotprod: bool = False
    gpu_backend: str = "none"
    gpu_name: str = ""
    gpu_vram_gib: float = 0.0
    gpu_unified_memory: bool = False
    storage_kind: str = "unknown"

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
                ("NEON", self.has_neon),
                ("DOTPROD", self.has_arm_dotprod),
            )
            if ok
        ) or "baseline"
        turbo = "enabled" if self.no_turbo == 0 else ("disabled" if self.no_turbo == 1 else "unknown")
        lines = [
            f"OS/Arch: {self.os_name} / {self.arch}",
            f"CPU: {self.cpu_model}",
            f"Topology: {p_desc} + {e_desc} | OMP_PLACES={self.omp_places_spec}",
            f"ISA: {isa}",
            f"Power: profile={self.platform_profile} | turbo={turbo}",
            f"Memory: {self.mem_avail_gib:.1f} GiB available / {self.mem_total_gib:.1f} GiB total",
        ]
        if self.gpu_backend != "none":
            mem_kind = "unified" if self.gpu_unified_memory else "dedicated"
            label = f"{self.gpu_name} ({self.gpu_backend})" if self.gpu_name else self.gpu_backend
            lines.append(f"GPU: {label} | {self.gpu_vram_gib:.1f} GiB {mem_kind} VRAM")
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


def _probe_gpu(os_name: str, arch: str, mem_total_gib: float) -> tuple[str, str, float, bool]:
    """Detect GPU backend (cuda/metal/rocm/none), name, VRAM GiB, and unified memory flag."""
    if os_name == "darwin" and arch in ("arm64", "aarch64"):
        return ("metal", "Apple Silicon GPU", round(mem_total_gib * 0.75, 2), True)
    if shutil.which("nvidia-smi"):
        try:
            proc = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                check=False,
                capture_output=True,
                text=True,
                timeout=2.0,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                line = proc.stdout.strip().splitlines()[0]
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 2:
                    name = parts[0]
                    vram_mib = float(parts[1])
                    return ("cuda", name, round(vram_mib / 1024.0, 2), False)
        except (OSError, subprocess.SubprocessError, ValueError):
            pass
    if os_name == "linux":
        drm = Path("/sys/class/drm")
        if drm.is_dir():
            for vram_file in sorted(drm.glob("card*/device/mem_info_vram_total")):
                raw = _read_text(vram_file)
                if raw.isdigit():
                    vram_b = int(raw)
                    if vram_b >= 256 * 1024 * 1024:
                        return ("rocm", "AMD GPU", round(vram_b / (1024.0 ** 3), 2), False)
    return ("none", "", 0.0, False)


def _sysctl_str(key: str) -> str:
    try:
        proc = subprocess.run(["sysctl", "-n", key], check=False, capture_output=True, text=True, timeout=2.0)
        return proc.stdout.strip() if proc.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError):
        return ""


def _sysctl_int(key: str) -> int:
    raw = _sysctl_str(key)
    return int(raw) if raw.isdigit() else 0


def _discover_macos_topology(arch: str) -> HardwareTopology:
    cpu_model = _sysctl_str("machdep.cpu.brand_string") or ("Apple Silicon" if arch in ("arm64", "aarch64") else "macOS CPU")
    p_cnt = _sysctl_int("hw.perflevel0.logicalcpu") or _sysctl_int("hw.perflevel0.physicalcpu") or (os.cpu_count() or 1)
    e_cnt = _sysctl_int("hw.perflevel1.logicalcpu") or _sysctl_int("hw.perflevel1.physicalcpu")
    p_cpus = tuple(range(p_cnt))
    e_cpus = tuple(range(p_cnt, p_cnt + e_cnt)) if e_cnt > 0 else ()
    p_places = tuple((c,) for c in p_cpus)

    mem_bytes = _sysctl_int("hw.memsize")
    mem_total_gib = mem_bytes / (1024.0 ** 3) if mem_bytes > 0 else 0.0
    mem_avail_gib = mem_total_gib * 0.75
    try:
        vm = subprocess.run(["vm_stat"], check=False, capture_output=True, text=True, timeout=2.0)
        if vm.returncode == 0 and vm.stdout:
            m_pg = re.search(r"page size of (\d+) bytes", vm.stdout)
            page_sz = int(m_pg.group(1)) if m_pg else 16384
            pages = 0
            for label in ("Pages free:", "Pages inactive:", "Pages speculative:"):
                m = re.search(rf"{re.escape(label)}\s+(\d+)\.", vm.stdout)
                if m:
                    pages += int(m.group(1))
            if pages > 0:
                mem_avail_gib = (pages * page_sz) / (1024.0 ** 3)
    except (OSError, subprocess.SubprocessError):
        pass

    gpu_backend, gpu_name, gpu_vram_gib, gpu_unified = _probe_gpu("darwin", arch, mem_total_gib)
    is_arm = arch in ("arm64", "aarch64")
    compiler_tools = {
        "gcc": shutil.which("clang") is not None or shutil.which("gcc") is not None,
        "make": shutil.which("make") is not None,
        "glslc": shutil.which("glslc") is not None,
        "vulkan_header": False,
    }
    return HardwareTopology(
        cpu_model=cpu_model,
        p_core_cpus=p_cpus,
        e_core_cpus=e_cpus,
        p_core_places=p_places,
        has_avx_vnni=False,
        has_avx2=False,
        has_fma=False,
        platform_profile="macos",
        no_turbo=None,
        mem_total_gib=mem_total_gib,
        mem_avail_gib=mem_avail_gib,
        nvme_model="Apple NVMe" if is_arm else "",
        compiler_tools=compiler_tools,
        os_name="darwin",
        arch=arch,
        has_neon=is_arm,
        has_arm_dotprod=is_arm,
        gpu_backend=gpu_backend,
        gpu_name=gpu_name,
        gpu_vram_gib=gpu_vram_gib,
        gpu_unified_memory=gpu_unified,
        storage_kind="nvme" if is_arm else "unknown",
    )


def _discover_windows_topology(arch: str) -> HardwareTopology:
    """Discover CPU, RAM, and GPU topology on native Windows hosts."""
    import ctypes

    cpu_cnt = os.cpu_count() or 1
    cpu_model = platform.processor() or "Windows CPU"
    mem_total_gib = 0.0
    mem_avail_gib = 0.0
    try:
        class _MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        ms = _MEMORYSTATUSEX()
        ms.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):  # type: ignore[attr-defined]
            mem_total_gib = ms.ullTotalPhys / (1024.0 ** 3)
            mem_avail_gib = ms.ullAvailPhys / (1024.0 ** 3)
    except Exception:
        pass

    gpu_backend, gpu_name, gpu_vram_gib, gpu_unified = _probe_gpu("windows", arch, mem_total_gib)
    p_cpus = tuple(range(cpu_cnt))
    return HardwareTopology(
        cpu_model=cpu_model,
        p_core_cpus=p_cpus,
        e_core_cpus=(),
        p_core_places=tuple((c,) for c in p_cpus),
        has_avx_vnni=False,
        has_avx2=("amd64" in arch or "x86_64" in arch),
        has_fma=("amd64" in arch or "x86_64" in arch),
        platform_profile="windows",
        no_turbo=None,
        mem_total_gib=mem_total_gib,
        mem_avail_gib=mem_avail_gib,
        nvme_model="",
        compiler_tools={
            "gcc": shutil.which("gcc") is not None or shutil.which("cl") is not None,
            "make": shutil.which("make") is not None or shutil.which("nmake") is not None,
            "glslc": shutil.which("glslc") is not None,
            "vulkan_header": False,
        },
        os_name="windows",
        arch=arch,
        has_neon=False,
        has_arm_dotprod=False,
        gpu_backend=gpu_backend,
        gpu_name=gpu_name,
        gpu_vram_gib=gpu_vram_gib,
        gpu_unified_memory=gpu_unified,
        storage_kind="unknown",
    )


def discover_topology(
    *,
    sysfs_root: Path = Path("/sys"),
    proc_root: Path = Path("/proc"),
    vulkan_header_path: Path = Path("/usr/include/vulkan/vulkan.h"),
) -> HardwareTopology:
    """Inspect Linux sysfs / macOS sysctl / Windows APIs to discover CPU, RAM, GPU, and storage."""
    sys_name = platform.system().lower()
    arch = platform.machine().lower()
    is_live_linux_paths = (sysfs_root == Path("/sys") and proc_root == Path("/proc"))

    if is_live_linux_paths and sys_name == "darwin":
        return _discover_macos_topology(arch)
    if is_live_linux_paths and sys_name == "windows":
        return _discover_windows_topology(arch)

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
    storage_kind = "nvme" if nvme_model else "unknown"

    gpu_backend, gpu_name, gpu_vram_gib, gpu_unified = (
        _probe_gpu(sys_name, arch, mem_total_gib) if is_live_linux_paths else ("none", "", 0.0, False)
    )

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
        os_name=sys_name,
        arch=arch,
        has_neon=("neon" in flags or "asimd" in flags),
        has_arm_dotprod=("asimddp" in flags),
        gpu_backend=gpu_backend,
        gpu_name=gpu_name,
        gpu_vram_gib=gpu_vram_gib,
        gpu_unified_memory=gpu_unified,
        storage_kind=storage_kind,
    )


MODEL_PACK_SPECS: dict[str, dict[str, Any]] = {
    "baymax_micro_4b": {"size_gib": 2.60, "dense_gib": 2.60, "kv_per_1k_mb": 24.0, "is_moe": False},
    "baymax_balanced_9b": {"size_gib": 5.80, "dense_gib": 5.80, "kv_per_1k_mb": 36.0, "is_moe": False},
    "baymax_35b_ram12": {"size_gib": 11.73, "dense_gib": 2.27, "kv_per_1k_mb": 10.4, "is_moe": True},
    "baymax_35b_q4": {"size_gib": 20.28, "dense_gib": 2.27, "kv_per_1k_mb": 10.4, "is_moe": True},
}


@dataclass(frozen=True)
class PlacementPlan:
    """Auto-tuned GPU / RAM / SSD placement plan computed from detected device specs."""

    target_pack: str
    backend: str
    profile: str
    model_size_gib: float
    gpu_vram_gib: float
    ram_gib: float
    ssd_stream_gib: float
    os_headroom_gib: float
    ctx: int
    p_threads: int
    mtp_enabled: bool
    mtp_drafts: int
    direct_io: bool
    unified_memory: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_pack": self.target_pack,
            "backend": self.backend,
            "profile": self.profile,
            "model_size_gib": round(self.model_size_gib, 2),
            "gpu_vram_gib": round(self.gpu_vram_gib, 2),
            "ram_gib": round(self.ram_gib, 2),
            "ssd_stream_gib": round(self.ssd_stream_gib, 2),
            "os_headroom_gib": round(self.os_headroom_gib, 2),
            "ctx": self.ctx,
            "p_threads": self.p_threads,
            "mtp_enabled": self.mtp_enabled,
            "mtp_drafts": self.mtp_drafts,
            "direct_io": self.direct_io,
            "unified_memory": self.unified_memory,
        }

    def summary_lines(self) -> list[str]:
        tier = (
            f"GPU={self.gpu_vram_gib:.2f} GiB ({'unified' if self.unified_memory else 'dedicated'}) | "
            f"RAM={self.ram_gib:.2f} GiB | SSD={self.ssd_stream_gib:.2f} GiB | OS headroom={self.os_headroom_gib:.2f} GiB"
        )
        return [
            f"Auto-tuned placement: pack={self.target_pack} ({self.model_size_gib:.2f} GiB) | backend={self.backend} | profile={self.profile}",
            f"Memory split: {tier}",
            f"Runtime: ctx={self.ctx} | threads={self.p_threads} | mtp={'on(' + str(self.mtp_drafts) + ')' if self.mtp_enabled else 'off'} | direct_io={self.direct_io}",
        ]


def plan_device_placement(
    topology: HardwareTopology,
    *,
    target_pack: str | None = None,
    model_size_gib: float | None = None,
) -> PlacementPlan:
    """Compute a safe, balanced GPU / RAM / SSD split for the given hardware topology."""
    total_ram = max(0.0, float(topology.mem_total_gib))
    avail_ram = max(0.0, float(topology.mem_avail_gib))

    if total_ram >= 16.0:
        headroom = 1.5
    elif total_ram >= 12.0:
        headroom = 1.0
    else:
        headroom = 0.8

    usable_ram = max(0.0, total_ram - headroom)
    if avail_ram > 0.0:
        usable_ram = min(usable_ram, max(0.0, avail_ram - 0.8))

    if target_pack is None:
        if (not topology.gpu_unified_memory and topology.gpu_vram_gib >= 24.0) or (
            topology.gpu_unified_memory and total_ram >= 32.0
        ):
            chosen = "baymax_35b_q4"
        elif total_ram >= 14.0:
            chosen = "baymax_35b_ram12"
        elif total_ram >= 9.0:
            chosen = "baymax_balanced_9b"
        else:
            chosen = "baymax_micro_4b"
    else:
        chosen = target_pack

    spec = MODEL_PACK_SPECS.get(chosen, MODEL_PACK_SPECS["baymax_35b_ram12"])
    size_gib = float(model_size_gib if model_size_gib is not None else spec["size_gib"])

    gpu_alloc = 0.0
    ram_alloc = 0.0
    ssd_stream = 0.0
    backend = "native_c11"

    if topology.gpu_backend in ("cuda", "rocm") and not topology.gpu_unified_memory and topology.gpu_vram_gib > 0.0:
        backend = topology.gpu_backend
        safe_vram = max(0.0, float(topology.gpu_vram_gib) - 0.8)
        gpu_alloc = min(size_gib, safe_vram)
        rem = max(0.0, size_gib - gpu_alloc)
        ram_alloc = min(rem, usable_ram)
        ssd_stream = max(0.0, rem - ram_alloc)
    elif topology.gpu_backend == "metal" and topology.gpu_unified_memory:
        backend = "metal"
        shared_pool = min(max(0.0, float(topology.gpu_vram_gib)), usable_ram if usable_ram > 0 else total_ram * 0.75)
        gpu_alloc = min(size_gib, shared_pool)
        ram_alloc = 0.0
        ssd_stream = max(0.0, size_gib - gpu_alloc)
    else:
        backend = "native_c11" if topology.os_name == "linux" else "llama_cpp"
        cpu_ram_cap = min(usable_ram, 12.5) if total_ram <= 16.5 else usable_ram
        ram_alloc = min(size_gib, cpu_ram_cap)
        ssd_stream = max(0.0, size_gib - ram_alloc)

    if chosen == "baymax_35b_q4":
        profile = "quality"
    elif total_ram >= 14.0:
        profile = "baymax"
    elif total_ram >= 10.5:
        profile = "balanced"
    else:
        profile = "lean"

    if total_ram >= 24.0:
        ctx = 65536
    elif total_ram >= 14.0:
        ctx = 32768
    elif total_ram >= 10.0:
        ctx = 16384
    else:
        ctx = 8192

    p_threads = max(1, len(topology.p_core_cpus) if topology.p_core_cpus else topology.p_core_count)
    mtp_enabled = bool(spec["is_moe"])
    mtp_drafts = 3 if mtp_enabled else 0
    direct_io = ssd_stream > 0.01

    return PlacementPlan(
        target_pack=chosen,
        backend=backend,
        profile=profile,
        model_size_gib=round(size_gib, 2),
        gpu_vram_gib=round(gpu_alloc, 2),
        ram_gib=round(ram_alloc, 2),
        ssd_stream_gib=round(ssd_stream, 2),
        os_headroom_gib=round(headroom, 2),
        ctx=ctx,
        p_threads=p_threads,
        mtp_enabled=mtp_enabled,
        mtp_drafts=mtp_drafts,
        direct_io=direct_io,
        unified_memory=bool(topology.gpu_unified_memory),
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
