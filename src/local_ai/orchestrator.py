"""Multi-file milestone orchestrator, AST stub/import calibration gate, and rollback checkpoints."""

from __future__ import annotations

import ast
import asyncio
import contextlib
import inspect
import json
import os
import re
import shutil
import time
import uuid
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable

from .aci import build_error_receipt, extract_compiler_diagnostics, format_error_receipt
from .client import BaymaxClient, recover_tool_calls_from_text, repair_tool_json_args
from .discipline import GateSpec, run_goldfish_review, save_gates, verify_gates
from .harness import LoadGovernor, prune_stale_tool_outputs, sample_system_load
from .memory import BAYMAX_SYSTEM_PROMPT, BaymaxMemoryStore
from .permissions import ToolAccessPolicy
from .tools import TOOL_SCHEMAS, FileUndoStack, _record_file_state, create_git_checkpoint, execute_tool

_STUB_COMMENT_RE = re.compile(
    r"(?:#|//)\s*(?:TODO|FIXME|XXX|PLACEHOLDER)\b|unimplemented!\(\)|\bTODO\s*\(|UnsupportedOperationException\(",
    re.IGNORECASE,
)
_CODE_EXTS = frozenset(
    {
        ".py", ".ts", ".tsx", ".js", ".jsx", ".rs", ".go", ".c", ".h", ".cpp",
        ".sh", ".kt", ".kts", ".java", ".gradle", ".json", ".xml",
    }
)
_BRACE_EXTS = frozenset({".ts", ".tsx", ".js", ".jsx", ".rs", ".go", ".c", ".h", ".cpp", ".kt", ".kts", ".java", ".gradle"})
_SKIP_DIRS = frozenset({".git", ".venv", "venv", "node_modules", "__pycache__", ".pytest_cache", ".run", "models", "dist", "build"})
_READONLY_BUILD_TOOLS = frozenset(
    {"list_dir", "read_file", "search_files", "find_files", "repo_map", "kb_search", "read_symbol", "find_references"}
)
_STAGE4_TOOL_NAMES = frozenset(
    {"list_dir", "read_file", "search_files", "write_file", "edit_file", "multi_edit", "run_command", "run_checks"}
)
_REPAIR_TOOL_NAMES = frozenset({"write_file", "edit_file", "multi_edit"})
_STAGE4_TOOL_SCHEMAS: list[dict[str, Any]] = [
    t for t in TOOL_SCHEMAS if str((t.get("function") or {}).get("name") or "") in _STAGE4_TOOL_NAMES
]
_REPAIR_TOOL_SCHEMAS: list[dict[str, Any]] = [
    t for t in TOOL_SCHEMAS if str((t.get("function") or {}).get("name") or "") in _REPAIR_TOOL_NAMES
]
_STAGE4_THINK_CHAR_CAP = 1800
_PROBE_TOOLS: tuple[str, ...] = (
    "java", "javac", "gradle", "adb", "sdkmanager", "kotlin", "kotlinc",
    "python3", "pip3", "uv", "node", "npm", "pnpm", "rustc", "cargo",
    "go", "gcc", "clang", "make", "cmake", "git", "curl", "wget", "unzip", "tar",
)
_MANIFEST_NAMES: tuple[str, ...] = (
    "pyproject.toml", "requirements.txt", "package.json", "build.gradle",
    "build.gradle.kts", "settings.gradle", "settings.gradle.kts", "gradlew",
    "Cargo.toml", "go.mod", "CMakeLists.txt", "Makefile", "AndroidManifest.xml",
)
_PATH_IN_GOAL_RE = re.compile(r"(?:^|\s)((?:/|~/)[^\s,;'\"]+)")
SKILLS_DIR = (Path(__file__).resolve().parents[2] / "skills").resolve()
_PLAYBOOK_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("android", re.compile(r"\b(android|kotlin|jetpack|compose|apk|gradle|room\s+db|hilt|adb|material\s+you)\b", re.IGNORECASE)),
    ("web", re.compile(r"\b(website|web\s+app|webpage|frontend|html|css|react|vite|next\.?js|tailwind|dashboard|landing\s+page|spa)\b", re.IGNORECASE)),
    ("deploy", re.compile(r"\b(deploy|deployment|hosting|podman|docker|container|cloudflare|wrangler|vercel|systemd|nginx|ci/cd|gh\s+pages|github\s+pages)\b", re.IGNORECASE)),
    ("ai-models", re.compile(r"\b(gguf|quantiz\w*|mtp|colibri|baymax_engine|llama\.cpp|inference|benchmark\s+model|tok/s|fine[- ]?tun\w*|lora|weights|llm)\b", re.IGNORECASE)),
    ("linux-sys", re.compile(r"\b(fedora|dnf|rpm|flatpak|wayland|kde|pipewire|udev|systemctl|journalctl|ram\s+usage|background\s+process\w*|linux\s+service)\b", re.IGNORECASE)),
)


def list_playbooks(skills_dir: Path | None = None) -> list[dict[str, str]]:
    """Return all available on-demand domain playbooks in `skills/*.md`."""
    root = (skills_dir or SKILLS_DIR).resolve()
    if not root.is_dir():
        return []
    out: list[dict[str, str]] = []
    for p in sorted(root.glob("*.md")):
        first_line = ""
        try:
            for ln in p.read_text(encoding="utf-8", errors="replace").splitlines():
                s = ln.strip().lstrip("#").strip()
                if s:
                    first_line = s
                    break
        except OSError:
            pass
        out.append({"name": p.stem, "path": str(p), "title": first_line or p.stem})
    return out


def load_matching_playbook(goal: str, skills_dir: Path | None = None, *, max_chars: int = 3800) -> tuple[str, str] | None:
    """Return `(name, markdown_text)` for the strongest matching playbook, or None if unrelated."""
    text = _PATH_IN_GOAL_RE.sub(" ", goal or "").strip()
    if not text:
        return None
    root = (skills_dir or SKILLS_DIR).resolve()
    best_name = ""
    best_score = 0
    for name, pat in _PLAYBOOK_RULES:
        hits = len(pat.findall(text))
        if hits > best_score:
            cand = root / f"{name}.md"
            if cand.is_file():
                best_score = hits
                best_name = name
    if not best_name:
        return None
    body = (root / f"{best_name}.md").read_text(encoding="utf-8", errors="replace").strip()
    return best_name, body[:max_chars]


def extract_target_dir_from_goal(goal: str) -> Path | None:
    """Extract an explicit workspace directory path from a goal prompt if present."""
    for m in _PATH_IN_GOAL_RE.finditer(goal or ""):
        raw = m.group(1).rstrip(".,;:!?)'\"")
        if not raw or raw in ("/", "~", "~/"):
            continue
        cand = Path(raw).expanduser()
        # Ignore obvious URL fragments or single filenames with code extensions.
        if cand.suffix.lower() in {".py", ".kt", ".java", ".js", ".ts", ".json", ".md", ".txt", ".apk", ".zip"}:
            continue
        return cand.resolve()
    return None


def _find_tool_path(tool: str, root: Path) -> str | None:
    if tool == "gradle" and (root / "gradlew").is_file():
        return str((root / "gradlew").resolve())
    hit = shutil.which(tool)
    if hit:
        return hit
    home = Path.home()
    extra_dirs = [home / ".local" / "bin", home / ".local" / "share" / "uv" / "bin"]
    jdks_dir = home / ".local" / "jdks"
    if jdks_dir.is_dir():
        extra_dirs.extend(p / "bin" for p in sorted(jdks_dir.iterdir()) if (p / "bin").is_dir())
    opt_dir = home / ".local" / "opt"
    if opt_dir.is_dir():
        extra_dirs.extend(p / "bin" for p in sorted(opt_dir.iterdir()) if (p / "bin").is_dir())
    for d in extra_dirs:
        cand = d / tool
        if cand.is_file() and os.access(cand, os.X_OK):
            return str(cand.resolve())
    return None


def probe_workspace_toolchain(root: Path) -> dict[str, Any]:
    """Stage 1: probe workspace layout, manifests, disk free, and installed user/system tools."""
    resolved = root.resolve()
    resolved.mkdir(parents=True, exist_ok=True)
    tools_found: dict[str, str] = {}
    tools_missing: list[str] = []
    for t in _PROBE_TOOLS:
        found = _find_tool_path(t, resolved)
        if found:
            tools_found[t] = found
        else:
            tools_missing.append(t)

    home = Path.home()
    android_candidates = [
        Path(os.environ["ANDROID_HOME"]).expanduser() if os.environ.get("ANDROID_HOME") else None,
        Path(os.environ["ANDROID_SDK_ROOT"]).expanduser() if os.environ.get("ANDROID_SDK_ROOT") else None,
        home / "Android" / "Sdk",
    ]
    android_sdk = next((str(p.resolve()) for p in android_candidates if p and p.is_dir()), None)
    entries = sorted(p.name + ("/" if p.is_dir() else "") for p in resolved.iterdir())[:40]
    manifests = [name for name in _MANIFEST_NAMES if (resolved / name).exists()]
    try:
        free_gib = round(shutil.disk_usage(resolved).free / (1024**3), 1)
    except OSError:
        free_gib = -1.0

    return {
        "root": str(resolved),
        "entries": entries,
        "manifests": manifests,
        "disk_free_gib": free_gib,
        "android_sdk": android_sdk,
        "tools_found": tools_found,
        "tools_missing": tools_missing,
        "probed_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }


def format_env_summary(env_snap: dict[str, Any]) -> str:
    """Render a compact single-block summary of Stage 1 probe facts for blueprint/milestone prompts."""
    if not env_snap:
        return "(no probe snapshot)"
    found = ", ".join(sorted((env_snap.get("tools_found") or {}).keys())) or "none"
    missing = ", ".join(sorted(env_snap.get("tools_missing") or [])[:12]) or "none"
    entries = ", ".join((env_snap.get("entries") or [])[:16]) or "(empty directory)"
    parts = [
        f"root: {env_snap.get('root', '')} | free: {env_snap.get('disk_free_gib', '?')} GiB",
        f"entries: {entries}",
        f"manifests: {', '.join(env_snap.get('manifests') or []) or 'none'}",
        f"tools_found: {found}",
        f"tools_missing: {missing}",
    ]
    if env_snap.get("android_sdk"):
        parts.append(f"android_sdk: {env_snap['android_sdk']}")
    return "\n".join(parts)


@dataclass
class MilestoneSpec:
    """One cohesive 2-4 file build slice in a persisted multi-file project plan."""

    id: str
    title: str
    goal: str
    files: list[str] = field(default_factory=list)
    dependencies: list[str] = field(default_factory=list)
    verify_cmd: str = ""
    status: str = "pending"  # "pending" | "in_progress" | "done" | "failed"
    notes: str = ""
    last_error_receipt: str = ""


_MILESTONE_FIELDS = frozenset(MilestoneSpec.__dataclass_fields__.keys())


def _topo_sort_milestones(milestones: list[MilestoneSpec]) -> tuple[list[MilestoneSpec], list[str]]:
    """Return `(topologically_ordered, cycle_ids)` using Kahn's algorithm preserving original tie order."""
    if len(milestones) <= 1:
        if milestones and milestones[0].id in milestones[0].dependencies:
            return [], [milestones[0].id]
        return list(milestones), []
    by_id: dict[str, MilestoneSpec] = {m.id: m for m in milestones}
    orig_pos: dict[str, int] = {m.id: idx for idx, m in enumerate(milestones)}
    in_deg: dict[str, int] = {m.id: 0 for m in milestones}
    adj: dict[str, list[str]] = {m.id: [] for m in milestones}
    for m in milestones:
        seen_deps: set[str] = set()
        for dep in m.dependencies:
            if dep in by_id and dep not in seen_deps:
                seen_deps.add(dep)
                adj[dep].append(m.id)
                in_deg[m.id] += 1
    ready = sorted((mid for mid, deg in in_deg.items() if deg == 0), key=lambda mid: orig_pos[mid])
    ordered: list[MilestoneSpec] = []
    while ready:
        cur = ready.pop(0)
        ordered.append(by_id[cur])
        for nxt in adj[cur]:
            in_deg[nxt] -= 1
            if in_deg[nxt] == 0:
                ready.append(nxt)
                ready.sort(key=lambda mid: orig_pos[mid])
    if len(ordered) < len(milestones):
        placed = {m.id for m in ordered}
        cycle_ids = [m.id for m in milestones if m.id not in placed]
        return ordered, cycle_ids
    return ordered, []


def build_tool_install_recipe(
    tool: str,
    root: Path,
    env_snap: dict[str, Any] | None = None,
    *,
    which_fn: Callable[[str], str | None] = shutil.which,
) -> dict[str, Any] | None:
    """Return a deterministic user-space install or host substitution recipe for known tools."""
    name = (tool or "").strip().lower()
    found = dict((env_snap or {}).get("tools_found") or {})
    android_sdk = str((env_snap or {}).get("android_sdk") or "").strip()

    if name == "docker" and (found.get("podman") or which_fn("podman")):
        return {
            "tool": "docker",
            "strategy": "substitute",
            "substitute": "podman",
            "notes": "Fedora 45 ships `podman` instead of `docker`; no install needed.",
            "commands": [],
        }
    if name == "pip3":
        sub = "uv pip" if (found.get("uv") or which_fn("uv")) else "python3 -m pip"
        return {
            "tool": "pip3",
            "strategy": "substitute",
            "substitute": sub,
            "notes": f"`pip3` is absent globally; use `{sub}`.",
            "commands": [],
        }
    if name == "bun" and (found.get("pnpm") or which_fn("pnpm") or found.get("npm") or which_fn("npm")):
        sub = "pnpm" if (found.get("pnpm") or which_fn("pnpm")) else "npm"
        return {
            "tool": "bun",
            "strategy": "substitute",
            "substitute": sub,
            "notes": f"`bun` is absent globally; use `{sub}`.",
            "commands": [],
        }
    if name in ("vercel", "wrangler") and (found.get("npx") or which_fn("npx")):
        return {
            "tool": name,
            "strategy": "substitute",
            "substitute": f"npx {name}",
            "notes": f"`{name}` is absent globally; invoke via `npx {name}`.",
            "commands": [],
        }
    if name == "gradle":
        local_opt = Path.home() / ".local" / "opt"
        local_bin = Path.home() / ".local" / "bin"
        cmds = [
            (
                "python3 -c \""
                "import json, os, pathlib, shutil, stat, urllib.request, zipfile; "
                "opt = pathlib.Path.home() / '.local' / 'opt'; opt.mkdir(parents=True, exist_ok=True); "
                "lbin = pathlib.Path.home() / '.local' / 'bin'; lbin.mkdir(parents=True, exist_ok=True); "
                "ver = '8.12'; "
                "url = None\n"
                "try:\n"
                " data = json.loads(urllib.request.urlopen('https://services.gradle.org/versions/current', timeout=10).read().decode())\n"
                " ver = str(data.get('version') or ver); url = str(data.get('downloadUrl') or '') or None\n"
                "except Exception:\n"
                " pass\n"
                "url = url or f'https://services.gradle.org/distributions/gradle-{ver}-bin.zip'\n"
                "zip_path = pathlib.Path(f'/tmp/gradle-{ver}-bin.zip')\n"
                "urllib.request.urlretrieve(url, zip_path)\n"
                "zipfile.ZipFile(zip_path).extractall(opt)\n"
                "gbin = opt / f'gradle-{ver}' / 'bin' / 'gradle'\n"
                "gbin.chmod(gbin.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)\n"
                "link = lbin / 'gradle'\n"
                "link.unlink(missing_ok=True); link.symlink_to(gbin)\n"
                "print(f'installed gradle {ver} -> {link}')\""
            ),
            f"{local_bin / 'gradle'} --version",
        ]
        notes = f"Installs Gradle in user space under `{local_opt}/gradle-<ver>` and symlinks `{local_bin}/gradle` (no sudo)."
        if android_sdk:
            lp = root / "local.properties"
            if not lp.exists():
                cmds.insert(
                    0,
                    f"printf 'sdk.dir=%s\\n' {json.dumps(android_sdk)} > {json.dumps(str(lp))}",
                )
            notes += f" Also sets `sdk.dir={android_sdk}` in `local.properties`."
        return {
            "tool": "gradle",
            "strategy": "install_local",
            "local_bin": str(local_bin / "gradle"),
            "notes": notes,
            "commands": cmds,
        }
    return None


@dataclass
class ProjectPlan:
    """Persisted Phase-0 architectural blueprint, contracts, and milestone DAG."""

    job_id: str
    title: str
    goal: str
    root_dir: str
    architecture_summary: str
    contracts: dict[str, str] = field(default_factory=dict)
    milestones: list[MilestoneSpec] = field(default_factory=list)
    required_tools: list[str] = field(default_factory=list)
    expected_artifacts: list[str] = field(default_factory=list)
    env_snapshot: dict[str, Any] = field(default_factory=dict)
    stage: str = "blueprint"  # "probe"|"blueprint"|"tooling"|"milestones"|"verify"|"done"|"blocked"
    hard_blockers: list[str] = field(default_factory=list)
    autonomous: bool = False
    created_at: str = field(default_factory=lambda: time.strftime("%Y-%m-%dT%H:%M:%S"))
    updated_at: str = field(default_factory=lambda: time.strftime("%Y-%m-%dT%H:%M:%S"))

    def all_files(self) -> list[str]:
        ordered: list[str] = []
        for ms in self.milestones:
            for f in ms.files:
                if f not in ordered:
                    ordered.append(f)
        return ordered

    def save(self, tasks_root: Path) -> Path:
        self.updated_at = time.strftime("%Y-%m-%dT%H:%M:%S")
        job_dir = tasks_root / self.job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        plan_file = job_dir / "plan.json"
        plan_file.write_text(json.dumps(asdict(self), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        if self.env_snapshot:
            (job_dir / "env.json").write_text(
                json.dumps(self.env_snapshot, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
        gates = [
            GateSpec(id=ms.id, cmd=ms.verify_cmd, expect_exit=0)
            for ms in self.milestones
            if ms.verify_cmd.strip()
        ]
        if gates:
            save_gates(Path(self.root_dir), gates, path=job_dir / "GATES.json")
            save_gates(Path(self.root_dir), gates)
        bp_lines = [
            f"# {self.title}",
            "",
            f"- **Job ID:** `{self.job_id}`",
            f"- **Root:** `{self.root_dir}`",
            f"- **Stage:** `{self.stage}`",
            f"- **Goal:** {self.goal}",
            "",
            "## Architecture",
            self.architecture_summary or "(none)",
            "",
            "## Required Tools",
            ", ".join(f"`{t}`" for t in self.required_tools) if self.required_tools else "(none)",
            "",
            "## Expected Artifacts",
            ", ".join(f"`{a}`" for a in self.expected_artifacts) if self.expected_artifacts else "(none)",
            "",
            "## Module Contracts",
        ]
        for k, v in self.contracts.items():
            bp_lines.append(f"- `{k}`: {v}")
        bp_lines.extend(["", "## Milestones"])
        for ms in self.milestones:
            bp_lines.append(f"- [{ms.status}] **{ms.id}: {ms.title}** -> `{', '.join(ms.files)}`")
            if ms.verify_cmd:
                bp_lines.append(f"  - verify: `{ms.verify_cmd}`")
        if self.hard_blockers:
            bp_lines.extend(["", "## Hard Blockers"])
            for blk in self.hard_blockers:
                bp_lines.append(f"- {blk}")
        (job_dir / "BLUEPRINT.md").write_text("\n".join(bp_lines) + "\n", encoding="utf-8")
        return plan_file

    @classmethod
    def load(cls, plan_file: Path) -> "ProjectPlan":
        raw = json.loads(plan_file.read_text(encoding="utf-8"))
        milestones = [
            MilestoneSpec(**{k: v for k, v in m.items() if k in _MILESTONE_FIELDS})
            for m in (raw.get("milestones") or [])
            if isinstance(m, dict)
        ]
        return cls(
            job_id=str(raw["job_id"]),
            title=str(raw["title"]),
            goal=str(raw.get("goal") or ""),
            root_dir=str(raw["root_dir"]),
            architecture_summary=str(raw.get("architecture_summary") or ""),
            contracts=dict(raw.get("contracts") or {}),
            milestones=milestones,
            required_tools=[str(t) for t in (raw.get("required_tools") or []) if str(t).strip()],
            expected_artifacts=[str(a) for a in (raw.get("expected_artifacts") or []) if str(a).strip()],
            env_snapshot=dict(raw.get("env_snapshot") or {}),
            stage=str(raw.get("stage") or "blueprint"),
            hard_blockers=[str(b) for b in (raw.get("hard_blockers") or []) if str(b).strip()],
            autonomous=bool(raw.get("autonomous", False)),
            created_at=str(raw.get("created_at") or ""),
            updated_at=str(raw.get("updated_at") or ""),
        )


@dataclass
class CalibrationReport:
    """Cross-file static syntax, anti-stub, and import verification report."""

    ok: bool
    files_checked: int
    syntax_errors: list[str] = field(default_factory=list)
    stubs: list[str] = field(default_factory=list)
    import_errors: list[str] = field(default_factory=list)

    def format_issues(self) -> str:
        lines: list[str] = []
        for item in self.syntax_errors:
            lines.append(f"[syntax] {item}")
        for item in self.stubs:
            lines.append(f"[stub] {item}")
        for item in self.import_errors:
            lines.append(f"[import] {item}")
        return "\n".join(lines) if lines else "All checks clean."


def _build_local_python_index(root: Path) -> dict[str, tuple[Path, set[str], bool]]:
    """Map local Python module names (`pkg.mod` & `src`-stripped) -> `(path, exports, has_star_import)`."""
    index: dict[str, tuple[Path, set[str], bool]] = {}
    search_bases = [root]
    if (root / "src").is_dir():
        search_bases.append(root / "src")

    py_files: list[Path] = []
    for sub, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if d not in _SKIP_DIRS and not d.startswith(".")]
        for fn in files:
            if fn.endswith(".py"):
                py_files.append(Path(sub) / fn)

    for fp in py_files:
        exports: set[str] = set()
        has_star = False
        try:
            tree = ast.parse(fp.read_text(encoding="utf-8", errors="replace"), filename=str(fp))
        except SyntaxError:
            tree = None
        if tree is not None:
            for node in tree.body:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    exports.add(node.name)
                elif isinstance(node, ast.Assign):
                    for tgt in node.targets:
                        if isinstance(tgt, ast.Name):
                            exports.add(tgt.id)
                elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                    exports.add(node.target.id)
                elif isinstance(node, ast.ImportFrom):
                    for alias in node.names:
                        if alias.name == "*":
                            has_star = True
                        else:
                            exports.add(alias.asname or alias.name)
                elif isinstance(node, ast.Import):
                    for alias in node.names:
                        exports.add(alias.asname or alias.name.split(".")[0])

        for base in search_bases:
            try:
                rel = fp.relative_to(base)
            except ValueError:
                continue
            parts = list(rel.parts)
            if not parts:
                continue
            if parts[-1] == "__init__.py":
                mod_name = ".".join(parts[:-1])
            else:
                parts[-1] = parts[-1][:-3]
                mod_name = ".".join(parts)
            if mod_name:
                index[mod_name] = (fp, exports, has_star)
    return index


def _is_abstract_or_exception_class(class_node: ast.ClassDef | None) -> bool:
    if class_node is None:
        return False
    for base in class_node.bases:
        bname = ast.unparse(base) if hasattr(ast, "unparse") else ""
        if any(k in bname for k in ("Exception", "Error", "Protocol", "ABC")):
            return True
    return False


def _audit_single_python_file(
    fp: Path,
    rel_label: str,
    root: Path,
    py_index: dict[str, tuple[Path, set[str], bool]],
    *,
    syntax_errors: list[str],
    stubs: list[str],
    import_errors: list[str],
) -> None:
    src = fp.read_text(encoding="utf-8", errors="replace")
    try:
        tree = ast.parse(src, filename=str(fp))
    except SyntaxError as exc:
        syntax_errors.append(f"{rel_label}:{exc.lineno or 1}: {exc.msg}")
        return

    # 1. AST stub detection (empty pass / `...` / `raise NotImplementedError` outside abstract/Exception).
    parent_class: dict[int, ast.ClassDef] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            for child in node.body:
                parent_class[id(child)] = node

    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        cls = parent_class.get(id(node))
        if _is_abstract_or_exception_class(cls):
            continue
        decs = {getattr(d, "id", "") or getattr(d, "attr", "") for d in node.decorator_list}
        if "abstractmethod" in decs:
            continue
        body = list(node.body)
        if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str):
            body = body[1:]
        if not body:
            continue
        if len(body) == 1:
            stmt = body[0]
            if isinstance(stmt, ast.Pass):
                stubs.append(f"{rel_label}:{stmt.lineno}: empty `pass` stub in `{node.name}`")
            elif isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and stmt.value.value is Ellipsis:
                stubs.append(f"{rel_label}:{stmt.lineno}: ellipsis `...` stub in `{node.name}`")
            elif isinstance(stmt, ast.Raise) and isinstance(stmt.exc, (ast.Call, ast.Name)):
                exc_name = stmt.exc.func.id if isinstance(stmt.exc, ast.Call) and isinstance(stmt.exc.func, ast.Name) else getattr(stmt.exc, "id", "")
                if exc_name == "NotImplementedError":
                    stubs.append(f"{rel_label}:{stmt.lineno}: `raise NotImplementedError` stub in `{node.name}`")

    # 2. Cross-file local import resolution check.
    cur_mod_parts: list[str] = []
    for base in (root / "src", root):
        if base.is_dir():
            try:
                rel = fp.relative_to(base)
                parts = list(rel.parts)
                if parts[-1] == "__init__.py":
                    cur_mod_parts = parts[:-1]
                else:
                    parts[-1] = parts[-1][:-3]
                    cur_mod_parts = parts
                break
            except ValueError:
                pass

    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if node.level > 0:
                if len(cur_mod_parts) < node.level:
                    import_errors.append(f"{rel_label}:{node.lineno}: invalid relative import depth level={node.level}")
                    continue
                pkg_prefix = cur_mod_parts[: len(cur_mod_parts) - node.level]
                target_mod = ".".join([*pkg_prefix, *([mod] if mod else [])])
            else:
                target_mod = mod

            # Check if target_mod or its root package belongs to local workspace modules.
            root_pkg = target_mod.split(".")[0] if target_mod else ""
            is_local = (
                target_mod in py_index
                or node.level > 0
                or any(k == root_pkg or k.startswith(root_pkg + ".") for k in py_index)
            )
            if not is_local or not target_mod:
                continue
            if target_mod not in py_index:
                import_errors.append(f"{rel_label}:{node.lineno}: local module `{target_mod}` does not exist")
                continue
            _tpath, exports, has_star = py_index[target_mod]
            if not has_star:
                for alias in node.names:
                    if alias.name == "*":
                        continue
                    sub_mod = f"{target_mod}.{alias.name}"
                    if alias.name not in exports and sub_mod not in py_index:
                        import_errors.append(
                            f"{rel_label}:{node.lineno}: `{alias.name}` not exported by `{target_mod}`"
                        )


def _check_balanced_delimiters(src: str, rel_label: str, syntax_errors: list[str]) -> None:
    """Lightweight delimiter balance check for brace languages (skips strings and comments)."""
    pairs = {")": "(", "]": "[", "}": "{"}
    stack: list[tuple[str, int]] = []
    i = 0
    line_no = 1
    n = len(src)
    while i < n:
        ch = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if ch == "\n":
            line_no += 1
            i += 1
            continue
        if ch == "/" and nxt == "/":
            end = src.find("\n", i + 2)
            if end == -1:
                break
            i = end
            continue
        if ch == "/" and nxt == "*":
            end = src.find("*/", i + 2)
            if end == -1:
                syntax_errors.append(f"{rel_label}:{line_no}: unclosed block comment")
                return
            line_no += src.count("\n", i, end + 2)
            i = end + 2
            continue
        if ch in ('"', "'", "`"):
            quote = ch
            i += 1
            while i < n:
                c2 = src[i]
                if c2 == "\\" and quote != "`":
                    i += 2
                    continue
                if c2 == "\n":
                    line_no += 1
                    if quote != "`":
                        break
                if c2 == quote:
                    i += 1
                    break
                i += 1
            continue
        if ch in "([{":
            stack.append((ch, line_no))
        elif ch in ")]}":
            if not stack or stack[-1][0] != pairs[ch]:
                syntax_errors.append(f"{rel_label}:{line_no}: unmatched `{ch}`")
                return
            stack.pop()
        i += 1
    if stack:
        op, ln = stack[-1]
        syntax_errors.append(f"{rel_label}:{ln}: unclosed `{op}`")


_BAD_ANDROID_COORDS: tuple[str, ...] = (
    "com.google.android.material:material:5.",
    "androidx.compose:compose-runtime",
    "androidx.compose:compose-animation",
    "androidx.compose:compose-test",
    "androidx.compose.material3:material3-window-size:",
)


def _audit_android_gradle_file(
    fp: Path,
    rel_label: str,
    resolved_root: Path,
    txt: str,
    syntax_errors: list[str],
) -> None:
    """Catch common AGP 8 / Kotlin DSL / Manifest mistakes deterministically before Gradle runs."""
    name = fp.name
    norm_rel = rel_label.replace("\\", "/")
    if name in ("settings.gradle.kts", "settings.gradle"):
        if "include(" not in txt and not re.search(r"^\s*include\s+['\"]", txt, re.MULTILINE):
            syntax_errors.append(f'{rel_label}: missing include(":app") module declaration')
        return
    if norm_rel.endswith("app/build.gradle.kts"):
        if re.search(r"(?<!is)minifyEnabled\b", txt):
            syntax_errors.append(f"{rel_label}: use Kotlin DSL `isMinifyEnabled` instead of Groovy `minifyEnabled`")
        if "$kotlin_version" in txt:
            syntax_errors.append(f"{rel_label}: undefined `$kotlin_version` in Kotlin DSL")
        if m_ex := re.search(r"excludes\s*\{([^}]*)\}", txt, re.DOTALL):
            if "+=" not in m_ex.group(1):
                syntax_errors.append(f"{rel_label}: use `resources.excludes += ...` in Kotlin DSL")
        for bad in _BAD_ANDROID_COORDS:
            if bad in txt:
                syntax_errors.append(
                    f"{rel_label}: nonexistent Maven coordinate `{bad}`; use verified `skills/android.md` dependencies"
                )
        return
    if norm_rel == "build.gradle.kts" and (resolved_root / "app" / "build.gradle.kts").is_file():
        if "plugins" not in txt and "buildscript" not in txt:
            syntax_errors.append(f"{rel_label}: root build.gradle.kts missing `plugins {{ ... apply false }}` block")
        return
    if name == "gradle.properties":
        if any(ln.lstrip().startswith("//") for ln in txt.splitlines()):
            syntax_errors.append(f"{rel_label}: gradle.properties uses `#` comments, not `//`")
        if "android.enableR8" in txt:
            syntax_errors.append(f"{rel_label}: `android.enableR8` is removed in AGP 7+; delete it")
        return
    if name == "local.properties":
        if m_ndk := re.search(r"^\s*ndk\.dir\s*=\s*(.+)$", txt, re.MULTILINE):
            if not Path(m_ndk.group(1).strip()).exists():
                syntax_errors.append(f"{rel_label}: `ndk.dir` points to nonexistent path; remove `ndk.dir`")
        return
    if name == "AndroidManifest.xml":
        if re.search(r"<manifest\b[^>]*\bpackage\s*=", txt) and (resolved_root / "app" / "build.gradle.kts").is_file():
            syntax_errors.append(
                f"{rel_label}: remove deprecated `package=...` from `<manifest>` (AGP 8 uses `namespace` in app/build.gradle.kts)"
            )
        res_dir = resolved_root / "app" / "src" / "main" / "res"
        if "@mipmap/ic_launcher" in txt and not list(res_dir.glob("mipmap*/*ic_launcher*")):
            syntax_errors.append(
                f"{rel_label}: references missing `@mipmap/ic_launcher`; remove `android:icon`/`roundIcon` or create the resource"
            )
        if m_th := re.search(r'android:theme="@style/([^"]+)"', txt):
            style_name = m_th.group(1)
            defined = False
            for xml_f in res_dir.glob("values*/*.xml"):
                try:
                    if f'name="{style_name}"' in xml_f.read_text(encoding="utf-8", errors="replace"):
                        defined = True
                        break
                except OSError:
                    continue
            if not defined:
                syntax_errors.append(
                    f"{rel_label}: references missing `@style/{style_name}`; use `@android:style/Theme.Material.Light.NoActionBar` or define it in res/values/themes.xml"
                )


_BAD_KT_SYMBOLS: tuple[tuple[str, str], ...] = (
    ("androidx.compose.ui.toolkit.", "nonexistent import; use `androidx.compose.ui.tooling.preview.Preview`"),
    ("androidx.compose.foundation.reversing", "nonexistent import; remove it"),
    ("androidx.compose.material3.DarkColorScheme", "nonexistent class; use `darkColorScheme(...)`"),
    ("androidx.compose.material3.LightColorScheme", "nonexistent class; use `lightColorScheme(...)`"),
    ("androidx.compose.material3.DynamicColor", "nonexistent class; use `dynamicDarkColorScheme(context)` / `dynamicLightColorScheme(context)`"),
    ("androidx.compose.ui.window.WindowState", "nonexistent Android Compose class; remove it"),
    ("androidx.compose.ui.platform.LocalWindowContext", "nonexistent Android Compose class; use `LocalContext.current`"),
    ("VERSION_CODES.VANILLA", "nonexistent constant; use `Build.VERSION_CODES.S` for Material You dynamic colors"),
)
_UNCOMMENTED_PROSE_WIDGET_RE = re.compile(
    r"^\s*(?:Filled tonal button|Outlined button|Elevated button|Text button|Icon button|Floating action button)\s*$",
    re.IGNORECASE,
)


def audit_kotlin_android_source(
    fp: Path,
    rel_label: str,
    resolved_root: Path,
    txt: str,
    syntax_errors: list[str],
) -> None:
    """Catch hallucinated Kotlin/Compose/Room APIs and uncommented prose before Gradle runs."""
    del fp, resolved_root
    if re.search(r":\s*RoomDatabase\s*\(\s*\)", txt):
        if "@Database" not in txt:
            syntax_errors.append(
                f"{rel_label}: RoomDatabase subclass missing @Database(entities = [...], version = 1, exportSchema = false) annotation"
            )
        if not re.search(r"\babstract\s+class\s+\w+\s*:\s*RoomDatabase\s*\(\s*\)", txt):
            syntax_errors.append(
                f"{rel_label}: RoomDatabase subclass must be `abstract class <Name> : RoomDatabase()` with no constructor parameters"
            )
    if "@Dao" in txt and re.search(r"\bfun\s+\w+\s*\([^)]*\)\s*:\s*(?:java\.lang\.)?Void\b", txt):
        syntax_errors.append(
            f"{rel_label}: Kotlin Room @Dao methods must return Unit (omit `: Void`), Int, Long, or Flow<...>, never Void"
        )
    for ln_no, line in enumerate(txt.splitlines(), 1):
        if _UNCOMMENTED_PROSE_WIDGET_RE.match(line):
            syntax_errors.append(
                f"{rel_label}:{ln_no}: uncommented prose line `{line.strip()}` in Kotlin code; prefix comments with //"
            )
    if re.search(r"(?m)^\s*import\s+[^\n]*\.WindowState\b", txt) or re.search(r"\b\w+\s*:\s*WindowState\b", txt):
        syntax_errors.append(
            f"{rel_label}: Android Jetpack Compose has no WindowState class; delete the WindowState import and parameter"
        )
    for slice_txt in re.split(r"(?m)^(?=@Composable\b)", txt):
        m_fn = re.search(r"\bfun\s+((?:[A-Za-z0-9_]+\.)?[A-Za-z0-9_]+)\s*\(", slice_txt)
        if not m_fn:
            continue
        fn_name = m_fn.group(1)
        if fn_name.startswith(("RowScope.", "ColumnScope.")):
            continue
        if re.search(r"Modifier(?:\s*\n?\s*\.[A-Za-z0-9_]+\([^)]*\))*\s*\n?\s*\.weight\s*\(", slice_txt) and not re.search(
            r"\b(?:Row|Column)\s*[({]", slice_txt
        ):
            syntax_errors.append(
                f"{rel_label}: Modifier.weight(...) inside `{fn_name}` requires RowScope/ColumnScope; "
                f"accept `modifier: Modifier = Modifier` and pass `Modifier.weight(1f)` from the parent Row/Column "
                f"(or declare `fun RowScope.{fn_name}`)"
            )
    for bad_sym, fix_hint in _BAD_KT_SYMBOLS:
        if bad_sym in txt:
            syntax_errors.append(f"{rel_label}: `{bad_sym}` ({fix_hint})")
    if re.search(r"\bMaterialTheme\s*\([^)]*(?<![A-Za-z])color\s*=", txt):
        syntax_errors.append(f"{rel_label}: Material3 MaterialTheme uses `colorScheme = ...`, not `color = ...`")
    for m_cs in re.finditer(r"(?:lightColorScheme|darkColorScheme)\s*\(([^)]*)\)", txt, re.DOTALL):
        if re.search(r"\b(?:onSuccess|onWarning|onInfo|success|warning|info)\s*=", m_cs.group(1)):
            syntax_errors.append(
                f"{rel_label}: Material3 lightColorScheme/darkColorScheme has no success/warning/info parameters"
            )
            break
    if re.search(r"\bRow\s*\([^)]*\bhorizontalAlignment\s*=", txt):
        syntax_errors.append(
            f"{rel_label}: Compose Row uses `horizontalArrangement` and `verticalAlignment`, not `horizontalAlignment`"
        )
    if re.search(r"\bColumn\s*\([^)]*\bhorizontalArrangement\s*=", txt):
        syntax_errors.append(
            f"{rel_label}: Compose Column uses `verticalArrangement` and `horizontalAlignment`, not `horizontalArrangement`"
        )
    if re.search(r"\b(?:OutlinedTextField|TextField)\s*\([^)]*\b(?:placeholder|label)\s*=\s*Text\s*\(", txt):
        syntax_errors.append(
            f"{rel_label}: OutlinedTextField/TextField placeholder/label expects a @Composable lambda `{{ Text(...) }}`, not `Text(...)`"
        )


def fast_static_file_lint(path: Path, content: str, root: Path | None = None) -> list[str]:
    """Sub-millisecond static lint for `.kt`, `.kts`, `.xml`, and `.properties` writes/edits."""
    issues: list[str] = []
    rel_label = path.name
    resolved_root = (root or path.parent).resolve()
    ext = path.suffix.lower()
    if ext == ".xml":
        try:
            ET.fromstring(content)
        except ET.ParseError as exc:
            issues.append(f"{rel_label}: malformed XML ({exc})")
    _audit_android_gradle_file(path, rel_label, resolved_root, content, issues)
    if ext == ".kt":
        audit_kotlin_android_source(path, rel_label, resolved_root, content, issues)
    if ext in (".kt", ".kts"):
        _check_balanced_delimiters(content, rel_label, issues)
    return issues


def audit_workspace_files(root: Path, files: list[str] | None = None) -> CalibrationReport:
    """Run syntax, anti-stub, delimiter balance, XML, Android/Gradle, Kotlin/Compose/Room, and import calibration."""
    resolved_root = root.resolve()
    targets: list[Path] = []
    if files:
        for rel in files:
            cand = (resolved_root / rel).resolve() if not Path(rel).is_absolute() else Path(rel).resolve()
            if cand.is_file():
                targets.append(cand)
    else:
        for sub, dirs, fns in os.walk(resolved_root):
            dirs[:] = [d for d in dirs if d not in _SKIP_DIRS and not d.startswith(".")]
            for fn in sorted(fns):
                p = Path(sub) / fn
                if p.suffix.lower() in _CODE_EXTS:
                    targets.append(p)

    py_index = _build_local_python_index(resolved_root)
    syntax_errors: list[str] = []
    stubs: list[str] = []
    import_errors: list[str] = []

    for fp in targets:
        try:
            rel_label = str(fp.relative_to(resolved_root))
        except ValueError:
            rel_label = fp.name
        ext = fp.suffix.lower()
        if ext in (".jar", ".apk"):
            if fp.name == "gradle-wrapper.jar":
                try:
                    sz = fp.stat().st_size
                except OSError:
                    sz = 0
                if sz > 500_000:
                    syntax_errors.append(
                        f"{rel_label}: corrupted oversized gradle-wrapper.jar ({sz} bytes); delete it and run `gradle wrapper` instead of downloading a zip"
                    )
            continue
        txt = fp.read_text(encoding="utf-8", errors="replace")
        for ln_no, line in enumerate(txt.splitlines(), 1):
            if _STUB_COMMENT_RE.search(line):
                stubs.append(f"{rel_label}:{ln_no}: {line.strip()[:80]}")
        _audit_android_gradle_file(fp, rel_label, resolved_root, txt, syntax_errors)
        if ext == ".kt":
            audit_kotlin_android_source(fp, rel_label, resolved_root, txt, syntax_errors)
        if ext == ".py":
            _audit_single_python_file(
                fp,
                rel_label,
                resolved_root,
                py_index,
                syntax_errors=syntax_errors,
                stubs=stubs,
                import_errors=import_errors,
            )
        elif ext == ".json":
            try:
                json.loads(txt)
            except ValueError as exc:
                syntax_errors.append(f"{rel_label}: invalid JSON ({exc})")
        elif ext == ".xml":
            try:
                ET.fromstring(txt)
            except ET.ParseError as exc:
                syntax_errors.append(f"{rel_label}: malformed XML ({exc})")
        elif ext in _BRACE_EXTS:
            _check_balanced_delimiters(txt, rel_label, syntax_errors)

    ok = not (syntax_errors or stubs or import_errors)
    return CalibrationReport(
        ok=ok,
        files_checked=len(targets),
        syntax_errors=syntax_errors,
        stubs=stubs,
        import_errors=import_errors,
    )


class MilestoneCheckpoint:
    """Snapshot file states before a milestone so failed milestones roll back cleanly."""

    def __init__(self, root: Path, files: list[str]) -> None:
        self.root = root.resolve()
        self.snapshots: dict[Path, bytes | None] = {}
        for rel in files:
            self.track(self.root / rel)

    def track(self, path: Path) -> None:
        resolved = path.resolve()
        if resolved in self.snapshots:
            return
        self.snapshots[resolved] = resolved.read_bytes() if resolved.is_file() else None

    def rollback(self) -> list[str]:
        restored: list[str] = []
        for path, old_bytes in self.snapshots.items():
            if old_bytes is None:
                if path.exists():
                    path.unlink()
                    restored.append(f"Removed {path.name}")
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(old_bytes)
                restored.append(f"Restored {path.name}")
        return restored


def _is_android_gradle_plan(plan: ProjectPlan) -> bool:
    hay = " ".join(
        [
            plan.goal,
            plan.architecture_summary,
            " ".join(plan.required_tools),
            *(f"{m.title} {m.goal} {' '.join(m.files)} {m.verify_cmd}" for m in plan.milestones),
        ]
    ).lower()
    return any(tok in hay for tok in ("android", "gradle", "gradlew", ".gradle.kts", "androidmanifest.xml", "assembledebug"))


def is_heavy_gradle_compile(cmd: str) -> bool:
    """Return True when `cmd` invokes a real Gradle build/compile/test task (not `-v` or `wrapper`)."""
    raw = (cmd or "").strip()
    if not raw:
        return False
    if not re.search(r"(?:^|[\s;&|/])(?:\./gradlew|gradle)\b", raw):
        return False
    low = raw.lower()
    return bool(re.search(r"\b(?:assemble\w*|bundle\w*|compile\w*|build|test\w*|check|installdebug|installrelease)\b", low))


def _build_android_compile_cmd() -> str:
    return (
        'export JAVA_HOME="$HOME/.local/jdks/jdk-17" ANDROID_HOME="$HOME/Android/Sdk" '
        'PATH="$HOME/.local/jdks/jdk-17/bin:$HOME/.local/bin:$PATH"; '
        '(test -x ./gradlew || gradle wrapper --gradle-version 8.7) && ./gradlew assembleDebug --no-daemon --console=plain'
    )


def _repair_file_priority(fp: Path, root: Path) -> tuple[int, str]:
    try:
        rel = str(fp.relative_to(root)).replace("\\", "/")
    except ValueError:
        rel = fp.name
    low = rel.lower()
    name = fp.name.lower()
    if (
        name in ("settings.gradle.kts", "settings.gradle", "build.gradle.kts", "build.gradle", "gradle.properties", "local.properties", "androidmanifest.xml")
        or "res/values/" in low
        or low.endswith(".xml")
    ):
        return (0, rel)
    if "/data/" in low or any(k in name for k in ("entity", "dao", "database")):
        return (1, rel)
    if "/theme/" in low or name in ("theme.kt", "color.kt", "colors.kt", "type.kt"):
        return (2, rel)
    if any(k in name for k in ("viewmodel", "repository", "parser")):
        return (3, rel)
    return (4, rel)


def _group_compiler_errors_by_file(
    raw_output: str,
    root: Path,
    static_report: CalibrationReport | None = None,
) -> list[tuple[Path, list[int], list[str]]]:
    """Group compiler & static lint errors by existing workspace file, sorted dependency-first."""
    resolved_root = root.resolve()
    root_prefix = str(resolved_root) + "/"
    clean = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", raw_output or "")
    by_file: dict[Path, tuple[list[int], list[str], set[str]]] = {}

    def _add(fp: Path, ln_no: int | None, msg: str) -> None:
        cand = fp.resolve()
        if not cand.is_file() or not str(cand).startswith(root_prefix):
            return
        entry = by_file.setdefault(cand, ([], [], set()))
        if ln_no is not None and ln_no > 0 and ln_no not in entry[0]:
            entry[0].append(ln_no)
        clipped = " ".join((msg or "").split())[:200]
        key = f"{ln_no or 0}:{clipped}"
        if clipped and key not in entry[2]:
            entry[2].add(key)
            entry[1].append(f"L{ln_no}: {clipped}" if ln_no else clipped)

    re_abs = re.compile(
        r"(?:^|\s)(?:e:\s+)?(?:file://)?(/[A-Za-z0-9_./\-]+\.(?:kt|kts|java|gradle|xml|properties)):(\d+)(?::\d+)?\s*(.*)$"
    )
    re_rel = re.compile(
        r"^(?:e:\s+)?((?:[A-Za-z0-9_.\-]+/)*[A-Za-z0-9_.\-]+\.(?:kt|kts|java|py|ts|tsx|js|rs|go|c|cpp|h|xml)):(\d+)(?::\d+)?[:\s]+(.*)$"
    )
    for line in clean.splitlines():
        s = line.strip()
        if not s:
            continue
        m = re_abs.search(s)
        if m:
            _add(Path(m.group(1)), int(m.group(2)), m.group(3))
            continue
        m2 = re_rel.match(s)
        if m2:
            raw_p = Path(m2.group(1))
            cand = raw_p if raw_p.is_absolute() else (resolved_root / raw_p)
            _add(cand, int(m2.group(2)), m2.group(3))

    if static_report is not None:
        for iss in (static_report.syntax_errors + static_report.stubs + static_report.import_errors):
            ms = re.match(r"^([^:\s]+)(?::(\d+))?:\s*(.+)$", iss.strip())
            if ms:
                raw_p = Path(ms.group(1))
                cand = raw_p if raw_p.is_absolute() else (resolved_root / raw_p)
                _add(cand, int(ms.group(2)) if ms.group(2) else None, ms.group(3))

    ordered_paths = sorted(by_file.keys(), key=lambda p: _repair_file_priority(p, resolved_root))
    return [(p, sorted(by_file[p][0]), by_file[p][1]) for p in ordered_paths]


def _targeted_repair_hints(err_lines: list[str]) -> str:
    """Return 1-3 crisp rule lines strictly matching this file's compiler errors."""
    joined = " ".join(err_lines)
    low = joined.lower()
    hints: list[str] = []
    if any(k in low for k in ("roomdatabase", "@database", "clearalltables", "@dao", ": void", "never void")):
        hints.append(
            "Room rule: @Database(entities = [HistoryEntity::class], version = 1, exportSchema = false) "
            "abstract class <Name> : RoomDatabase() (no constructor params); @Dao methods return Unit (omit : Void), Long, Int, or Flow<...>."
        )
    if any(k in low for k in ("theme", "colorscheme", "materialtheme", "vanilla", "dynamiccolor", "windowstate", "localwindowcontext", "onsuccess", "onwarning", "oninfo")):
        hints.append(
            "Material3 Theme rule: use Build.VERSION_CODES.S + dynamicDarkColorScheme(context)/dynamicLightColorScheme(context), "
            "MaterialTheme(colorScheme = cs, typography = Typography(), content = content); lightColorScheme/darkColorScheme do NOT accept onSuccess/onWarning/onInfo."
        )
    if any(k in low for k in ("outlinedtextfield", "horizontalalignment", "weight", "filled", "outlined", "reversing", "toolkit")):
        hints.append(
            "Compose rule: Row uses horizontalArrangement + verticalAlignment; OutlinedTextField placeholder/label takes lambda { Text(...) }; "
            "pass modifier: Modifier = Modifier into child composables instead of calling Modifier.weight(1f) outside RowScope/ColumnScope; prefix prose comments with //."
        )
    if "is protected" in low or "sealed class token" in low or "reference 'type'" in low:
        hints.append(
            "Kotlin sealed/data class rule: use data class Token(val type: TokenType, val value: String) and enum class TokenType "
            "(reference TokenType.OPERATOR, not Token.Type.OPERATOR)."
        )
    if "windowstate" in low:
        hints.append(
            "WindowState fix: DELETE any `import ...WindowState` line and DELETE any `windowState: WindowState = ...` parameter completely — "
            "Android Jetpack Compose has NO WindowState class."
        )
    if "expression 'weight'" in low or ".weight(" in low or "rowscope/columnscope" in low:
        hints.append(
            "Compose weight() fix: `Modifier.weight(1f)` ONLY compiles inside RowScope/ColumnScope. "
            "In the helper composable (e.g. KeypadButton), add parameter `modifier: Modifier = Modifier` and pass `modifier = modifier` to `Button(...)`, "
            "then pass `modifier = Modifier.weight(1f)` at the call site inside `Row { ... }` (OR change the declaration to `private fun RowScope.KeypadButton(...)`)."
        )
    return ("\n".join(hints) + "\n") if hints else ""


def _extract_sibling_api_hints(err_lines: list[str], target_fp: Path, root: Path) -> str:
    """Pull compact public declarations for sibling Kotlin files referenced in errors."""
    joined = " ".join(err_lines)
    refs: list[str] = []
    for m in re.finditer(r"in\s+'(?:[a-z0-9_]+/)*([A-Z][A-Za-z0-9_]+)'", joined):
        if m.group(1) not in refs:
            refs.append(m.group(1))
    for sym in ("Colors", "HistoryEntity", "HistoryDao", "HistoryDatabase"):
        if sym in joined and sym not in refs:
            refs.append(sym)
    if not refs:
        return ""
    blocks: list[str] = []
    total = 0
    for ref_name in refs[:2]:
        matches = [
            p for p in root.rglob(f"{ref_name}.kt")
            if p.is_file() and p.resolve() != target_fp.resolve()
        ]
        if not matches:
            continue
        p = matches[0]
        try:
            src_lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        decls = [
            ln.strip()[:90]
            for ln in src_lines
            if re.match(r"^\s*(?:class|data class|object|interface|fun|val)\s+", ln) and "private " not in ln
        ][:12]
        if not decls:
            continue
        blk = f"### {p.name}\n" + "\n".join(decls)
        if total + len(blk) > 520:
            break
        blocks.append(blk)
        total += len(blk)
    return ("Sibling API:\n" + "\n".join(blocks) + "\n") if blocks else ""


def normalize_gradle_compile_cmd(cmd: str) -> str:
    """Ensure heavy Gradle commands run with `--no-daemon --console=plain` and local JDK/SDK env."""
    raw = (cmd or "").strip()
    if not is_heavy_gradle_compile(raw):
        return raw

    def _inject_flags(m: re.Match[str]) -> str:
        seg = m.group(0)
        if "--no-daemon" not in seg:
            seg += " --no-daemon"
        if "--console" not in seg:
            seg += " --console=plain"
        return seg

    out = re.sub(
        r"(?:^|(?<=[\s;&|(]))(?:\./gradlew|gradle)\s+(?:assemble\w*|bundle\w*|compile\w*|build|check|test\w*|installdebug|installrelease)\b[^\n;&|]*",
        _inject_flags,
        raw,
        flags=re.IGNORECASE,
    )
    exports: list[str] = []
    home = Path.home()
    if "JAVA_HOME" not in out and (home / ".local/jdks/jdk-17").is_dir():
        exports.append('JAVA_HOME="$HOME/.local/jdks/jdk-17"')
        exports.append('PATH="$HOME/.local/jdks/jdk-17/bin:$HOME/.local/bin:$PATH"')
    if "ANDROID_HOME" not in out and (home / "Android/Sdk").is_dir():
        exports.append('ANDROID_HOME="$HOME/Android/Sdk"')
    if exports:
        out = f"export {' '.join(exports)}; {out}"
    return out


def _detect_delivery_hooks(goal: str, expected_artifacts: list[str] | None = None) -> dict[str, bool]:
    low = (goal or "").lower()
    arts_low = " ".join(expected_artifacts or []).lower()
    wants_phase_md = bool(
        (re.search(r"\b(?:md\s+file|markdown|md)\b", low) and re.search(r"\b(?:every|each|per)\s+(?:phase|milestone|step)\b", low))
        or re.search(r"phase[_\-]?\d+\.md", arts_low)
    )
    wants_kde = bool(re.search(r"\bkde\s*connect\b|\bping\b.*\bphone\b|\bsend\b.*\bphone\b", low))
    wants_send_md = bool(wants_kde and (wants_phase_md or re.search(r"\b(?:send|share).*\bmd\b|\bmd\b.*\bphone\b", low)))
    wants_send_apk = bool(wants_kde and re.search(r"\bapk\b", low))
    return {
        "wants_phase_md": wants_phase_md,
        "wants_kde_connect": wants_kde,
        "wants_send_md": wants_send_md,
        "wants_send_apk": wants_send_apk,
    }


def _find_kdeconnect_device() -> str | None:
    if not shutil.which("kdeconnect-cli"):
        return None
    import subprocess as _sp

    for args in (["kdeconnect-cli", "-a", "--id-only"], ["kdeconnect-cli", "--list-available", "--id-only"]):
        try:
            proc = _sp.run(args, capture_output=True, text=True, timeout=6, check=False)
            if proc.returncode == 0:
                devs = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
                if devs:
                    return devs[0]
        except (OSError, _sp.SubprocessError):
            continue
    return None


def _write_phase_report(root: Path, plan: ProjectPlan, idx: int, ms: MilestoneSpec, verify_note: str) -> Path:
    out_file = root / f"phase_{idx}.md"
    file_lines: list[str] = []
    for rel in ms.files:
        p = (root / rel) if not Path(rel).is_absolute() else Path(rel)
        if p.is_file():
            try:
                lc = len(p.read_text(encoding="utf-8", errors="replace").splitlines())
            except OSError:
                lc = 0
            file_lines.append(f"- `{rel}` ({p.stat().st_size} bytes, {lc} lines)")
        else:
            file_lines.append(f"- `{rel}` (not present)")
    body = [
        f"# Phase {idx} — {ms.id}: {ms.title}",
        "",
        f"- **Project:** {plan.title}",
        f"- **Job ID:** `{plan.job_id}`",
        f"- **Status:** completed",
        f"- **Completed At:** {time.strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "## Goal",
        ms.goal or "(none)",
        "",
        "## Files",
        *(file_lines or ["- (none)"]),
        "",
        "## Verification",
        f"- `{ms.verify_cmd or 'CalibrationReport (syntax/stubs/imports)'}` -> {verify_note}",
        "",
    ]
    out_file.write_text("\n".join(body), encoding="utf-8")
    return out_file


def sanitize_project_plan(plan: ProjectPlan) -> list[str]:
    """Deterministically repair hallucinated tools, paths, and impossible verify commands in a blueprint."""
    repairs: list[str] = []
    root = Path(plan.root_dir).resolve()
    root_prefix = str(root) + "/"
    is_android = _is_android_gradle_plan(plan)

    # 1. Normalize absolute workspace paths to relative and drop placeholder/tool-binary entries from ms.files.
    for ms in plan.milestones:
        cleaned_files: list[str] = []
        for raw_f in ms.files:
            f = raw_f.strip()
            if not f:
                continue
            if f.startswith(root_prefix):
                f = f[len(root_prefix) :]
            if f.endswith("gradle/wrapper/gradle-wrapper.jar") or f == "gradle-wrapper.jar":
                repairs.append(
                    f"Dropped generated binary `{raw_f}` from {ms.id}.files (generate via `gradle wrapper`)"
                )
                continue
            if any(bad in f for bad in ("/.local/opt/", "/.local/bin/", "gradle-8.x", "gradle-9.x")):
                repairs.append(f"Dropped non-source tool path `{raw_f}` from {ms.id}.files")
                continue
            if f not in cleaned_files:
                cleaned_files.append(f)
        ms.files = cleaned_files

    # 2. Android/Gradle toolchain sanity: standalone kotlinc/kotlin is NOT used; Gradle handles Kotlin+Compose+Room.
    if is_android:
        new_tools: list[str] = []
        for t in plan.required_tools:
            tl = t.lower()
            if tl in ("kotlinc", "kotlin"):
                repairs.append(f"Removed unnecessary `{t}` from required_tools (Gradle provides Kotlin compiler)")
                continue
            if tl not in {x.lower() for x in new_tools}:
                new_tools.append(t)
        if "java" not in {x.lower() for x in new_tools}:
            new_tools.append("java")
        if "gradle" not in {x.lower() for x in new_tools} and not (root / "gradlew").is_file():
            new_tools.append("gradle")
            repairs.append("Added missing `gradle` to required_tools")
        plan.required_tools = new_tools

    # 2b. Prune stale `hard_blockers` for dropped Android tools or tools that are now installed.
    if plan.hard_blockers:
        kept_blockers: list[str] = []
        for blk in plan.hard_blockers:
            m_tool = re.match(r"^Missing tool `([^`]+)`", blk.strip())
            if m_tool:
                tname = m_tool.group(1).strip()
                if is_android and tname.lower() in ("kotlinc", "kotlin"):
                    repairs.append(f"Removed stale hard blocker for unnecessary `{tname}`")
                    continue
                if _find_tool_path(tname, root):
                    repairs.append(f"Cleared resolved hard blocker for `{tname}`")
                    continue
            kept_blockers.append(blk)
        plan.hard_blockers = kept_blockers

    # 3. Repair impossible / hallucinated verify_cmd strings across ordered milestones.
    ordered, _cycles = _topo_sort_milestones(plan.milestones)
    wrapper_exists = (root / "gradlew").is_file()
    for ms in ordered or plan.milestones:
        cmd = (ms.verify_cmd or "").strip()
        if not cmd:
            continue
        orig_cmd = cmd

        # 3a. Strip inline Gradle zip downloads from verify_cmd (Stage 3 installs Gradle cleanly).
        if re.search(r"curl\s+.*gradle-[\d.]+-bin\.zip", cmd):
            segs = [s.strip() for s in cmd.split("&&") if not re.search(r"gradle-[\d.]+-bin\.zip|\.local/opt|\.local/bin/gradle", s)]
            cmd = " && ".join(segs).strip()
            repairs.append(f"Stripped redundant Gradle download from {ms.id}.verify_cmd (handled by Stage 3)")

        # 3b. Replace hallucinated `kotlinc ... room-compiler-plugin.jar` or bare `kotlinc` in Android/Gradle plans.
        if is_android and re.search(r"\bkotlinc\b", cmd):
            real_files = [f for f in ms.files if not f.endswith((".jar", ".apk"))]
            if real_files:
                checks = " && ".join(f"test -s {json.dumps(f)}" for f in real_files[:6])
                cmd = checks
            else:
                cmd = "true"
            repairs.append(f"Replaced hallucinated `kotlinc` check in {ms.id}.verify_cmd with file verification")

        # 3c. Fix `./gradlew` invoked before `gradlew` exists.
        creates_wrapper = any(
            f in ("gradlew", "gradle/wrapper/gradle-wrapper.jar", "gradle/wrapper/gradle-wrapper.properties")
            for f in ms.files
        ) or ("gradle wrapper" in cmd.lower())
        if "./gradlew" in cmd and not wrapper_exists and "test -x ./gradlew" not in cmd:
            if "assembledebug" in cmd.lower():
                cmd = re.sub(
                    r"\./gradlew\s+assembleDebug(?:\s+--no-daemon)?",
                    "(test -x ./gradlew && ./gradlew assembleDebug --no-daemon || gradle assembleDebug --no-daemon)",
                    cmd,
                )
                repairs.append(f"Made {ms.id}.verify_cmd fall back to `gradle` when `./gradlew` is absent")
            else:
                cmd = cmd.replace("./gradlew", "gradle")
                repairs.append(f"Rewrote premature `./gradlew` -> `gradle` in {ms.id}.verify_cmd (wrapper not yet created)")
        if creates_wrapper:
            wrapper_exists = True

        ms.verify_cmd = cmd if cmd != "" else orig_cmd
        # Clear stale error receipts referencing removed/rewritten commands so resumed prompts aren't poisoned.
        if ms.last_error_receipt and (
            ("./gradlew" in ms.last_error_receipt and "./gradlew" not in ms.verify_cmd)
            or ("kotlinc" in ms.last_error_receipt and "kotlinc" not in ms.verify_cmd)
            or ("room-compiler-plugin" in ms.last_error_receipt)
        ):
            ms.last_error_receipt = ""
            repairs.append(f"Cleared stale error receipt on {ms.id} (referenced rewritten verify_cmd)")

    # Also clear any stale `./gradlew`, `kotlinc`, or misclassified `test_failure` receipt.
    for ms in plan.milestones:
        if ms.last_error_receipt and (
            ("./gradlew" in ms.last_error_receipt and "./gradlew" not in (ms.verify_cmd or ""))
            or (is_android and "kotlinc" in ms.last_error_receipt)
            or (is_android and "error_type: test_failure" in ms.last_error_receipt and "FAILURE: Build failed" in ms.last_error_receipt)
        ):
            ms.last_error_receipt = ""
            repairs.append(f"Cleared stale error receipt on {ms.id} (obsolete failure)")

    return repairs


def parse_blueprint_json(raw_text: str, *, root: Path, goal: str) -> ProjectPlan:
    """Parse Phase-0 blueprint JSON into a validated `ProjectPlan`."""
    cleaned = (raw_text or "").strip()
    m_fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, re.DOTALL | re.IGNORECASE)
    if m_fence:
        cleaned = m_fence.group(1)
    elif "{" in cleaned and "}" in cleaned:
        cleaned = cleaned[cleaned.find("{") : cleaned.rfind("}") + 1]

    parsed, err = repair_tool_json_args(cleaned)
    if err or not isinstance(parsed, dict) or not parsed.get("milestones"):
        raise ValueError(err or "Blueprint JSON must contain non-empty `milestones` list.")

    milestones: list[MilestoneSpec] = []
    for idx, item in enumerate(parsed.get("milestones") or [], 1):
        if not isinstance(item, dict):
            continue
        milestones.append(
            MilestoneSpec(
                id=str(item.get("id") or f"M{idx}"),
                title=str(item.get("title") or f"Milestone {idx}"),
                goal=str(item.get("goal") or ""),
                files=[str(f) for f in (item.get("files") or []) if str(f).strip()],
                dependencies=[str(d) for d in (item.get("dependencies") or []) if str(d).strip()],
                verify_cmd=str(item.get("verify_cmd") or "").strip(),
                status="pending",
            )
        )
    if not milestones:
        raise ValueError("No valid milestones parsed from blueprint.")

    required_tools = [str(t).strip() for t in (parsed.get("required_tools") or []) if str(t).strip()]
    job_id = f"{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    plan = ProjectPlan(
        job_id=job_id,
        title=str(parsed.get("title") or goal[:60]).strip(),
        goal=goal.strip(),
        root_dir=str(root.resolve()),
        architecture_summary=str(parsed.get("architecture_summary") or "").strip(),
        contracts={str(k): str(v) for k, v in (parsed.get("contracts") or {}).items()},
        milestones=milestones,
        required_tools=required_tools,
        expected_artifacts=[str(a).strip() for a in (parsed.get("expected_artifacts") or []) if str(a).strip()],
        stage="blueprint",
    )
    sanitize_project_plan(plan)
    return plan


def format_plan_summary(plan: ProjectPlan) -> str:
    """Render a crisp, readable Implementation Plan panel string from a `ProjectPlan`."""
    found_map = dict((plan.env_snapshot or {}).get("tools_found") or {})
    root = Path(plan.root_dir)
    tool_parts: list[str] = []
    for t in plan.required_tools:
        installed = bool(found_map.get(t) or _find_tool_path(t, root))
        tool_parts.append(f"{t} (ok)" if installed else f"{t} (missing -> Stage 3 local install)")
    lines = [
        f"Title: {plan.title}",
        f"Workspace: {plan.root_dir}",
        f"Architecture: {plan.architecture_summary or '(none)'}",
        f"Tools: {', '.join(tool_parts) if tool_parts else '(none)'}",
    ]
    if plan.contracts:
        lines.append("")
        lines.append("Contracts:")
        for k, v in plan.contracts.items():
            lines.append(f"  - {k}: {v}")
    lines.append("")
    lines.append(f"Milestones ({len(plan.milestones)}):")
    for ms in plan.milestones:
        deps = f" [after {', '.join(ms.dependencies)}]" if ms.dependencies else ""
        lines.append(f"  {ms.id}. {ms.title}{deps}")
        if ms.goal:
            lines.append(f"     Goal: {ms.goal}")
        if ms.files:
            lines.append(f"     Files: {', '.join(ms.files)}")
    if plan.expected_artifacts:
        lines.append("")
        lines.append(f"Expected Artifacts: {', '.join(plan.expected_artifacts)}")
    return "\n".join(lines)


def verify_expected_artifacts(root: Path, patterns: list[str]) -> tuple[list[str], list[str]]:
    """Stage 5: verify every declared deliverable artifact exists on disk with non-zero size."""
    resolved = root.resolve()
    verified: list[str] = []
    missing: list[str] = []
    for raw in patterns:
        pat = (raw or "").strip()
        if not pat:
            continue
        if any(ch in pat for ch in "*?[]"):
            matches = [p for p in resolved.glob(pat) if p.is_file() and p.stat().st_size > 0]
            if matches:
                best = max(matches, key=lambda p: p.stat().st_mtime)
                verified.append(f"{best.relative_to(resolved)} ({best.stat().st_size} bytes)")
            else:
                missing.append(pat)
        else:
            cand = (resolved / pat) if not Path(pat).is_absolute() else Path(pat)
            if cand.is_file() and cand.stat().st_size > 0:
                verified.append(f"{pat} ({cand.stat().st_size} bytes)")
            else:
                missing.append(pat)
    return verified, missing


async def draft_project_blueprint(
    *,
    client: BaymaxClient,
    model: str,
    root: Path,
    goal: str,
    governor: LoadGovernor,
    env_snapshot: dict[str, Any] | None = None,
    autonomous: bool = False,
    playbook: tuple[str, str] | None = None,
    tasks_root: Path | None = None,
    planning_thinking: str | None = None,
    on_progress: Callable[[str], None] | None = None,
) -> ProjectPlan:
    """Stage 2: draft Architecture Blueprint & Contract Spec (max `xhigh` planning in `/auto`, JSON retry on truncation)."""
    budget = governor.current_budget()
    if planning_thinking is not None:
        primary_thinking = planning_thinking
    elif autonomous:
        # Honor max planning effort (`xhigh`) in /auto unless host RAM is truly critical.
        primary_thinking = "low" if budget.pressure == "critical" else "xhigh"
    else:
        primary_thinking = governor.clamp_thinking("high", budget)

    env_block = format_env_summary(env_snapshot or {})
    pb_block = (
        f"\n\nMatched Domain Playbook (`skills/{playbook[0]}.md`):\n{playbook[1]}"
        if playbook and playbook[1].strip()
        else ""
    )
    base_user = (
        f"Workspace root: {root}\n"
        f"Goal: {goal}\n\n"
        f"Stage 1 Environment Probe:\n{env_block}"
        f"{pb_block}\n\n"
        "Return strict JSON with keys (use RELATIVE file paths inside the workspace root; do NOT invent a wrapper folder or write outside root):\n"
        "Rules: keep milestones small (1-3 cohesive files each where possible). For Android/Gradle, NEVER require standalone `kotlinc`/`kotlin`, NEVER use `-Xplugin=room-compiler-plugin.jar`, and NEVER invoke `./gradlew` before `gradle wrapper` creates it (use `gradle`).\n"
        '{"title": "...", "architecture_summary": "...", '
        '"required_tools": ["python3"], '
        '"expected_artifacts": ["path/or/glob"], '
        '"contracts": {"path/to/module.py": "exports func(x)->y, ClassA"}, '
        '"milestones": [{"id": "M1", "title": "...", "goal": "...", '
        '"files": ["..."], "dependencies": [], "verify_cmd": "..."}]}'
    )
    max_tok_by_level = {"xhigh": 6144, "high": 5120, "medium": 3584, "low": 2560, "off": 2048}
    supports_resp_fmt = False
    try:
        sig = inspect.signature(client.stream_chat)
        supports_resp_fmt = (
            "response_format" in sig.parameters
            or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        )
    except (TypeError, ValueError):
        supports_resp_fmt = False

    def _dump_failure(attempt_idx: int, level: str, finish_reason: str | None, reasoning: str, content: str, err: str) -> Path | None:
        if tasks_root is None:
            return None
        try:
            fail_dir = tasks_root / "failed_blueprints"
            fail_dir.mkdir(parents=True, exist_ok=True)
            out_file = fail_dir / f"{time.strftime('%Y%m%d_%H%M%S')}_a{attempt_idx}.txt"
            out_file.write_text(
                f"goal: {goal}\n"
                f"attempt: {attempt_idx} | thinking: {level} | finish_reason: {finish_reason}\n"
                f"error: {err}\n\n"
                f"=== CONTENT ({len(content)} chars) ===\n{content}\n\n"
                f"=== REASONING ({len(reasoning)} chars) ===\n{reasoning}\n",
                encoding="utf-8",
            )
            return out_file
        except OSError:
            return None

    async def _attempt(attempt_idx: int, level: str, *, strict_json: bool) -> tuple[str, str, str | None, dict[str, int]]:
        prompt = [
            {
                "role": "system",
                "content": (
                    "You are Baymax Architect. Output ONLY valid JSON designing a complete, zero-placeholder "
                    "application architecture broken into 2-4 file dependency-ordered milestones."
                    + (" Do NOT think out loud or emit markdown fences — start directly with `{`." if strict_json else "")
                ),
            },
            {"role": "user", "content": base_user},
        ]
        stream_kwargs: dict[str, Any] = {
            "model": model,
            "messages": prompt,
            "thinking_level": level,
            "tools": None,
            "max_tokens": max_tok_by_level.get(level, 3584),
        }
        if strict_json and supports_resp_fmt:
            stream_kwargs["response_format"] = {"type": "json_object"}

        content_chunks: list[str] = []
        reasoning_chunks: list[str] = []
        finish_reason: str | None = None
        usage: dict[str, int] = {}
        t0 = time.perf_counter()
        last_ping = 0.0
        async with governor.inference_lock:
            async with contextlib.aclosing(client.stream_chat(**stream_kwargs)) as stream:
                async for ev in stream:
                    if ev.kind == "reasoning":
                        reasoning_chunks.append(ev.text)
                    elif ev.kind == "content":
                        content_chunks.append(ev.text)
                    elif ev.kind == "usage" and ev.usage:
                        usage.update(ev.usage)
                    elif ev.kind == "done" and ev.finish_reason:
                        finish_reason = ev.finish_reason
                    if on_progress is not None:
                        now = time.perf_counter()
                        if now - last_ping >= 0.4:
                            last_ping = now
                            r_n = sum(len(x) for x in reasoning_chunks)
                            c_n = sum(len(x) for x in content_chunks)
                            phase = "drafting JSON" if c_n > 0 else "planning"
                            on_progress(
                                f"Stage 2/6 {phase} (attempt {attempt_idx}, effort={level}, "
                                f"think={r_n}c, json={c_n}c, {now - t0:.0f}s)"
                            )
        return "".join(content_chunks), "".join(reasoning_chunks), finish_reason, usage

    attempts: list[str] = [primary_thinking]
    if primary_thinking != "off":
        attempts.append("off")

    last_err = ""
    last_dump: Path | None = None
    for idx, lvl in enumerate(attempts, 1):
        strict_json = idx > 1 or lvl == "off"
        if on_progress is not None:
            on_progress(f"Stage 2/6 planning (attempt {idx}/{len(attempts)}, effort={lvl})")
        content_txt, reasoning_txt, finish_reason, usage = await _attempt(idx, lvl, strict_json=strict_json)
        if usage:
            governor.stats.record(
                prompt_tokens=usage.get("prompt_tokens"),
                completion_tokens=usage.get("completion_tokens"),
            )
        candidate = content_txt.strip()
        if not candidate and reasoning_txt.strip() and "{" in reasoning_txt and "}" in reasoning_txt:
            candidate = reasoning_txt
        try:
            plan = parse_blueprint_json(candidate, root=root, goal=goal)
            if env_snapshot:
                plan.env_snapshot = env_snapshot
            plan.autonomous = autonomous
            return plan
        except Exception as exc:
            last_err = (
                f"{exc} (attempt={idx}, effort={lvl}, finish={finish_reason or 'unknown'}, "
                f"reasoning={len(reasoning_txt)}c, content={len(content_txt)}c)"
            )
            last_dump = _dump_failure(idx, lvl, finish_reason, reasoning_txt, content_txt, str(exc))
            if idx < len(attempts) and on_progress is not None:
                on_progress(
                    f"Stage 2/6 attempt {idx} ({lvl}) failed ({finish_reason or 'bad JSON'}) -> retrying JSON-only (effort=off)"
                )
    if last_dump is not None:
        raise ValueError(f"{last_err} | raw saved: {last_dump}")
    raise ValueError(last_err)


async def run_tooling_self_heal(
    *,
    plan: ProjectPlan,
    client: BaymaxClient,
    model: str,
    memory: BaymaxMemoryStore,
    policy: ToolAccessPolicy,
    governor: LoadGovernor,
    undo_stack: FileUndoStack | None = None,
    file_state: dict[Path, tuple[int, int]] | None = None,
    sandbox_mode: str = "off",
    approve_fn: Callable[[str, dict[str, Any]], Awaitable[tuple[bool, str]]] | None = None,
    notify: Callable[[str], None] | None = None,
    max_steps: int = 6,
) -> tuple[list[str], list[str]]:
    """Stage 3: detect missing required_tools and autonomously install them locally in user space."""
    root = Path(plan.root_dir).resolve()
    missing = [t for t in plan.required_tools if not _find_tool_path(t, root)]
    if not missing:
        return [], []
    if notify:
        notify(f"[Build {plan.job_id}] Stage 3 Tooling Self-Heal: missing {missing} -> installing locally...")

    prev_auto = bool(getattr(policy, "autonomous_local", False))
    policy.autonomous_local = True
    substituted: list[str] = []
    remaining_for_llm: list[str] = []
    try:
        # Step 3a: deterministic zero-LLM substitutions and local install recipes first.
        for t in missing:
            recipe = build_tool_install_recipe(t, root, plan.env_snapshot)
            if recipe is None:
                remaining_for_llm.append(t)
                continue
            if recipe["strategy"] == "substitute":
                sub = str(recipe["substitute"])
                substituted.append(f"{t}->{sub}")
                if notify:
                    notify(f"[Build {plan.job_id}] Stage 3 recipe: `{t}` -> use `{sub}` ({recipe['notes']})")
                continue
            if recipe["strategy"] == "install_local":
                if notify:
                    notify(f"[Build {plan.job_id}] Stage 3 recipe: installing `{t}` in user space...")
                recipe_ok = True
                for r_cmd in recipe["commands"]:
                    p_args = {"command": r_cmd, "timeout_s": 180}
                    dec = policy.check("run_command", p_args)
                    if dec == "deny":
                        recipe_ok = False
                        break
                    if dec == "ask":
                        if approve_fn is None:
                            recipe_ok = False
                            break
                        ok_a, _why = await approve_fn("run_command", p_args)
                        if not ok_a:
                            recipe_ok = False
                            break
                    r_res = await execute_tool(
                        "run_command",
                        p_args,
                        root,
                        memory=memory,
                        undo_stack=undo_stack,
                        file_state=file_state,
                        sandbox_mode=sandbox_mode,
                    )
                    if not r_res.ok:
                        recipe_ok = False
                        break
                if not (recipe_ok and _find_tool_path(t, root)):
                    remaining_for_llm.append(t)

        # Step 3b: fall back to LLM self-heal loop only for tools without resolved recipes.
        msgs: list[dict[str, Any]] = [
            {"role": "system", "content": BAYMAX_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"[Stage 3 Tooling Self-Heal | {plan.title}]\n"
                    f"Workspace: {root}\n"
                    f"Missing tools: {', '.join(remaining_for_llm)}\n"
                    "Install each missing tool locally in user space (`~/.local/opt/<tool>` + symlink in "
                    "`~/.local/bin/`, `.venv/`, or project-local wrapper like `./gradlew`). "
                    "Do NOT use `sudo` or ask permission. Verify each with `<tool> --version`."
                ),
            },
        ]
        for _step in range(max_steps if remaining_for_llm else 0):
            cur_budget = governor.current_budget()
            eff_think = governor.clamp_thinking("medium", cur_budget)
            content_parts: list[str] = []
            tool_calls: list[dict[str, Any]] = []
            async with governor.inference_lock:
                async with contextlib.aclosing(
                    client.stream_chat(
                        model=model,
                        messages=msgs,
                        thinking_level=eff_think,
                        tools=TOOL_SCHEMAS,
                        max_tokens=cur_budget.default_max_tokens,
                    )
                ) as stream:
                    async for ev in stream:
                        if ev.kind == "content":
                            content_parts.append(ev.text)
                        elif ev.kind == "tool_calls":
                            tool_calls = ev.tool_calls
            asst: dict[str, Any] = {"role": "assistant", "content": "".join(content_parts).strip() or None}
            if tool_calls:
                asst["tool_calls"] = tool_calls
            msgs.append(asst)
            if not tool_calls:
                break
            for tc in tool_calls:
                fn = tc.get("function") or {}
                t_name = str(fn.get("name") or "")
                p_args, p_err = repair_tool_json_args(fn.get("arguments") or "{}")
                if p_err or p_args is None:
                    out_txt = p_err or "Error: invalid JSON args"
                else:
                    dec = policy.check(t_name, p_args)
                    if dec == "deny":
                        out_txt = f"Denied `{t_name}` by active policy."
                    elif dec == "ask":
                        if approve_fn is not None:
                            ok_a, why = await approve_fn(t_name, p_args)
                            if not ok_a:
                                out_txt = why or f"Denied `{t_name}`."
                            else:
                                r = await execute_tool(
                                    t_name, p_args, root, memory=memory, undo_stack=undo_stack,
                                    file_state=file_state, sandbox_mode=sandbox_mode,
                                )
                                out_txt = r.output
                        else:
                            out_txt = f"Permission required for `{t_name}` (needs user/root)."
                    else:
                        r = await execute_tool(
                            t_name, p_args, root, memory=memory, undo_stack=undo_stack,
                            file_state=file_state, sandbox_mode=sandbox_mode,
                        )
                        out_txt = r.output
                msgs.append({"role": "tool", "tool_call_id": tc["id"], "name": t_name, "content": out_txt})
    finally:
        policy.autonomous_local = prev_auto

    sub_names = {item.split("->", 1)[0] for item in substituted}
    resolved_now = [t for t in missing if _find_tool_path(t, root)] + substituted
    still_missing = [t for t in missing if not _find_tool_path(t, root) and t not in sub_names]
    plan.env_snapshot = probe_workspace_toolchain(root)
    for t in still_missing:
        msg = f"Missing tool `{t}` (could not install in user space)"
        if msg not in plan.hard_blockers:
            plan.hard_blockers.append(msg)
    return resolved_now, still_missing


async def run_project_build(
    *,
    plan: ProjectPlan,
    client: BaymaxClient,
    model: str,
    memory: BaymaxMemoryStore,
    policy: ToolAccessPolicy,
    governor: LoadGovernor,
    undo_stack: FileUndoStack | None = None,
    file_state: dict[Path, tuple[int, int]] | None = None,
    sandbox_mode: str = "off",
    approve_fn: Callable[[str, dict[str, Any]], Awaitable[tuple[bool, str]]] | None = None,
    notify: Callable[[str], None] | None = None,
    on_progress: Callable[[str], None] | None = None,
    heavy_cmd_runner: Callable[[str, Path, str, bool], Awaitable[tuple[int, str]]] | None = None,
    max_steps_per_milestone: int | None = None,
    run_self_heal: bool = False,
    run_goldfish: bool = False,
) -> dict[str, Any]:
    """Execute the 6-stage build FSM in isolated fresh milestone contexts with calibration & rollback."""
    root = Path(plan.root_dir).resolve()
    tasks_root = memory.root / "tasks"
    if not plan.env_snapshot:
        plan.env_snapshot = await asyncio.to_thread(probe_workspace_toolchain, root)
    delivery_hooks = _detect_delivery_hooks(plan.goal, plan.expected_artifacts)
    plan_repairs = sanitize_project_plan(plan)
    matched_pb = load_matching_playbook(plan.goal)
    is_android_plan = _is_android_gradle_plan(plan)
    plan.stage = "tooling" if run_self_heal and plan.required_tools else "milestones"
    plan.save(tasks_root)
    completed: list[str] = []
    failed: list[str] = []
    skipped: list[str] = []
    tooling_resolved: list[str] = []
    tooling_missing: list[str] = []
    phase_reports: list[str] = []

    trace_file = tasks_root / plan.job_id / "trace.log"

    def _emit(msg: str) -> None:
        try:
            trace_file.parent.mkdir(parents=True, exist_ok=True)
            with trace_file.open("a", encoding="utf-8") as fh:
                fh.write(f"[{time.strftime('%Y-%m-%dT%H:%M:%S')}] {msg}\n")
        except OSError:
            pass
        if notify:
            notify(msg)

    for rep in plan_repairs:
        _emit(f"[Build {plan.job_id}] blueprint fix: {rep}")

    if is_android_plan:
        bad_wrapper = root / "gradle" / "wrapper" / "gradle-wrapper.jar"
        if bad_wrapper.is_file():
            try:
                if bad_wrapper.stat().st_size > 500_000:
                    bad_wrapper.unlink()
                    _emit(
                        f"[Build {plan.job_id}] removed corrupted oversized gradle-wrapper.jar (>500 KB); generate with `gradle wrapper` instead."
                    )
            except OSError:
                pass

    async def _run_delivery_cmd(cmd_str: str, label: str) -> bool:
        p_args = {"command": cmd_str, "timeout_s": 30}
        dec = policy.check("run_command", p_args)
        if dec == "deny":
            _emit(f"  · delivery ({label}) skipped: policy denied")
            return False
        if dec == "ask":
            if approve_fn is None:
                _emit(f"  · delivery ({label}) skipped: needs user approval")
                return False
            ok_a, _why = await approve_fn("run_command", p_args)
            if not ok_a:
                _emit(f"  · delivery ({label}) declined by user")
                return False
        r = await execute_tool(
            "run_command", p_args, root, memory=memory, undo_stack=undo_stack,
            file_state=file_state, sandbox_mode=sandbox_mode,
        )
        _emit(f"  · delivery ({label}) -> {'ok' if r.ok else r.summary}")
        return bool(r.ok)

    if run_self_heal and plan.required_tools:
        tooling_resolved, tooling_missing = await run_tooling_self_heal(
            plan=plan,
            client=client,
            model=model,
            memory=memory,
            policy=policy,
            governor=governor,
            undo_stack=undo_stack,
            file_state=file_state,
            sandbox_mode=sandbox_mode,
            approve_fn=approve_fn,
            notify=notify,
        )
        plan.save(tasks_root)

    plan.stage = "milestones"
    plan.save(tasks_root)
    prev_auto = bool(getattr(policy, "autonomous_local", False))
    if plan.autonomous and policy.mode.value in ("auto-edit", "yolo"):
        policy.autonomous_local = True

    try:
        git_snap = create_git_checkpoint(root, label=f"pre-build-{plan.job_id}")
        if git_snap.get("ok"):
            _emit(f"[Build {plan.job_id}] git checkpoint saved: {git_snap['ref']} ({git_snap['oid']})")

        ordered_milestones, cycle_ids = _topo_sort_milestones(plan.milestones)
        if cycle_ids:
            msg = f"Milestone dependency cycle detected: {', '.join(cycle_ids)}"
            if msg not in plan.hard_blockers:
                plan.hard_blockers.append(msg)
            plan.stage = "blocked"
            plan.save(tasks_root)
            return {
                "ok": False,
                "stage": "blocked",
                "job_id": plan.job_id,
                "completed": [],
                "failed": [],
                "skipped": cycle_ids,
                "total_milestones": len(plan.milestones),
                "tooling_resolved": tooling_resolved,
                "tooling_missing": tooling_missing,
                "artifacts_verified": [],
                "artifacts_missing": [],
                "error_receipts": {},
                "hard_blockers": list(plan.hard_blockers),
                "goldfish": None,
                "plan_path": str(tasks_root / plan.job_id / "plan.json"),
                "env_path": str(tasks_root / plan.job_id / "env.json"),
            }
        plan.milestones = ordered_milestones
        ms_by_id = {m.id: m for m in plan.milestones}

        env_summary = format_env_summary(plan.env_snapshot)
        for ms_idx, ms in enumerate(plan.milestones, 1):
            if ms.status == "done":
                completed.append(ms.id)
                continue
            unmet_deps = [d for d in ms.dependencies if d in ms_by_id and ms_by_id[d].status != "done"]
            if unmet_deps:
                skipped.append(ms.id)
                ms.notes = f"Skipped because dependency not done: {', '.join(unmet_deps)}"
                _emit(f"[Build {plan.job_id}] Stage 4 · {ms.id} skipped (blocked on {unmet_deps})")
                continue

            expected_src = [f for f in ms.files if not f.endswith((".apk", ".jar"))]
            artifact_targets = [f for f in ms.files if f.endswith((".apk", ".jar"))]
            is_heavy_ms = is_heavy_gradle_compile(ms.verify_cmd) or bool(artifact_targets)

            async def _check_milestone_complete() -> tuple[bool, CalibrationReport]:
                miss = [f for f in expected_src if not (root / f).is_file()]
                if miss:
                    return False, CalibrationReport(ok=False, files_checked=0)
                rep = await asyncio.to_thread(audit_workspace_files, root, ms.files)
                if not rep.ok:
                    return False, rep
                if ms.verify_cmd:
                    if heavy_cmd_runner is not None and is_heavy_gradle_compile(ms.verify_cmd):
                        v_code, _v_out = await heavy_cmd_runner(
                            ms.verify_cmd, root, f"{ms.id} Gradle compile", delivery_hooks["wants_kde_connect"]
                        )
                        return v_code == 0, rep
                    gate_rep = await asyncio.to_thread(
                        verify_gates,
                        root,
                        [GateSpec(id=ms.id, cmd=ms.verify_cmd, expect_exit=0)],
                        sandbox_mode=sandbox_mode,
                    )
                    return bool(gate_rep.all_passed), rep
                return True, rep

            prev_status = ms.status
            snap = sample_system_load()
            budget = governor.current_budget(snap)
            ms.status = "in_progress"
            plan.save(tasks_root)
            _emit(
                f"[Build {plan.job_id}] Stage 4 · {ms.id}: {ms.title} | effort=low | files={ms.files} | "
                f"host={snap.mem_available_gib:.1f} GiB free ({budget.pressure})"
            )

            checkpoint = MilestoneCheckpoint(root, ms.files)
            contract_block = "\n".join(f"- {k}: {v}" for k, v in plan.contracts.items()) or "(none)"
            dep_files_preview: list[str] = []
            if not is_heavy_ms:
                for dep_id in ms.dependencies:
                    dep_ms = ms_by_id.get(dep_id)
                    if dep_ms:
                        for df in dep_ms.files:
                            dp = root / df
                            if dp.is_file():
                                dep_files_preview.append(
                                    f"### {df}\n" + "\n".join(dp.read_text(encoding="utf-8", errors="replace").splitlines()[:45])
                                )
            prior_receipt_block = (
                f"\nPrior Failure Receipt (fix this root cause first):\n{ms.last_error_receipt}\n"
                if ms.last_error_receipt
                else ""
            )

            ready_tools = [
                f"{t}->{plan.env_snapshot['tools_found'][t]}"
                for t in plan.required_tools
                if (plan.env_snapshot.get("tools_found") or {}).get(t)
            ]
            ready_tools_block = (
                "Already installed tools (do NOT reinstall or re-download): "
                + ", ".join(ready_tools)
                + "\n"
                if ready_tools
                else ""
            )
            if max_steps_per_milestone is not None:
                step_limit = max_steps_per_milestone
            elif is_heavy_ms or any(k in (ms.verify_cmd or "").lower() for k in ("assembledebug", "gradle", "pytest", "npm run build", "cargo build")):
                step_limit = max(24, len(plan.all_files()) + 10)
            else:
                step_limit = max(14, len(ms.files) * 2 + 6)
            is_config_or_build = any(
                Path(f).name in (
                    "settings.gradle.kts", "build.gradle.kts", "gradle.properties", "local.properties",
                    "AndroidManifest.xml", "package.json", "pyproject.toml", "Dockerfile",
                )
                or f.endswith((".apk", ".gradle", ".gradle.kts"))
                for f in ms.files
            ) or any(k in (ms.verify_cmd or "").lower() for k in ("gradle", "assembledebug", "npm ", "podman"))
            cfg_issues_block = ""
            if is_android_plan and is_config_or_build:
                cfg_files = [
                    "settings.gradle.kts",
                    "build.gradle.kts",
                    "app/build.gradle.kts",
                    "gradle.properties",
                    "local.properties",
                    "app/src/main/AndroidManifest.xml",
                ]
                cfg_rep = await asyncio.to_thread(audit_workspace_files, root, cfg_files)
                if not cfg_rep.ok:
                    cfg_issues_block = (
                        "\n[Known Workspace Config Issues — fix these first before compiling:]\n"
                        + cfg_rep.format_issues()
                        + "\n"
                    )
            playbook_block = ""
            if matched_pb:
                pb_txt = matched_pb[1]
                if is_config_or_build and (not is_heavy_ms or bool(cfg_issues_block)):
                    playbook_block = f"\nVerified Domain Playbook (`skills/{matched_pb[0]}.md`):\n{pb_txt[:3400]}\n"
                elif "## Anti-Bug Rules" in pb_txt:
                    ab_slice = pb_txt[pb_txt.index("## Anti-Bug Rules") :]
                    playbook_block = f"\nVerified Domain Playbook (`skills/{matched_pb[0]}.md` excerpt):\n{ab_slice[:1400]}\n"
                else:
                    playbook_block = f"\nVerified Domain Playbook (`skills/{matched_pb[0]}.md` excerpt):\n{pb_txt[:1400]}\n"
            present_now = [f for f in expected_src if (root / f).is_file()]
            missing_now = [f for f in expected_src if not (root / f).is_file()]
            original_goal_clip = (plan.goal or "").strip()[:700]
            milestone_msgs: list[dict[str, Any]] = [
                {"role": "system", "content": BAYMAX_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"[Project Build: {plan.title} | {ms.id}]\n"
                        f"Workspace root: {root}\n"
                        f"Original User Goal: {original_goal_clip}\n"
                        f"Environment:\n{env_summary}\n"
                        + ready_tools_block
                        + f"Architecture: {plan.architecture_summary}\n"
                        f"Contracts:\n{contract_block}\n"
                        + playbook_block
                        + cfg_issues_block
                        + ("Dependency Interfaces:\n" + "\n".join(dep_files_preview) + "\n" if dep_files_preview else "")
                        + prior_receipt_block
                        + f"\nMilestone Task ({ms.id} - {ms.title}):\n{ms.goal}\n"
                        f"Target files to write completely (NO TODO/pass/ellipsis stubs): {', '.join(ms.files)}\n"
                        f"Target files right now -> PRESENT: {', '.join(present_now) or 'none'} | "
                        f"MISSING (create directly with write_file; do NOT call list_dir or read_file on MISSING files): "
                        f"{', '.join(missing_now) or 'none'}\n"
                        f"Write at most 1-2 files per turn (one `write_file` per step for large files) so tool calls never truncate. "
                        f"Work ONLY on this milestone's target files — the harness automatically handles phase .md reports, "
                        f"KDE Connect pings/shares, and later milestones once these files pass. "
                        f"Wait to summarize completion until every listed target file exists and is non-empty."
                    ),
                },
            ]

            repair_attempts = 0
            milestone_ok = False
            last_calibration_ok = False
            files_clean_so_far = False
            step_temperature: float | None = 0.15
            last_failure_text = ""
            attempt_receipt = ""
            last_cmd_receipt = ""
            hit_step_limit = False
            consecutive_readonly_steps = 0
            need_repair_think = False

            # Zero-LLM fast-path for resumed `failed` milestones whose files are already complete & passing.
            if prev_status == "failed" and expected_src and not missing_now:
                if is_heavy_ms:
                    all_arts_exist = bool(artifact_targets) and all(
                        (root / f).is_file() and (root / f).stat().st_size > 0 for f in artifact_targets
                    )
                    if all_arts_exist:
                        pre_all_rep = await asyncio.to_thread(audit_workspace_files, root, plan.all_files())
                        if pre_all_rep.ok:
                            oldest_art = min((root / f).stat().st_mtime for f in artifact_targets)
                            src_mtimes = [
                                (root / f).stat().st_mtime
                                for f in plan.all_files()
                                if not f.endswith((".apk", ".jar")) and (root / f).is_file()
                            ]
                            newest_src = max(src_mtimes) if src_mtimes else 0.0
                            if oldest_art >= newest_src:
                                milestone_ok = True
                                files_clean_so_far = True
                                _emit(
                                    f"[Build {plan.job_id}] {ms.id} APK & all sources are clean and up-to-date -> marking done."
                                )
                else:
                    already_ok, pre_rep = await _check_milestone_complete()
                    if pre_rep.ok and pre_rep.files_checked > 0:
                        files_clean_so_far = True
                    if already_ok:
                        milestone_ok = True
                        _emit(
                            f"[Build {plan.job_id}] {ms.id} already satisfies all target files & verify gate on disk -> marking done."
                        )

            # Multi-round Direct Compile -> Fast Per-File Repair Loop:
            # 1. Run Gradle directly when config files are clean.
            # 2. Group compiler & static lint errors by file (dependency-first) and fix 1 file per
            #    tiny isolated prompt (~800-2100 tok, 3 tools, thinking=off) to avoid 11k-tok prefills.
            # 3. Re-run Gradle automatically once all broken files are fixed (up to 3 rounds).
            if (
                not milestone_ok
                and is_android_plan
                and is_heavy_gradle_compile(ms.verify_cmd)
                and not cfg_issues_block
            ):
                direct_cmd = _build_android_compile_cmd()
                prev_err_total: int | None = None
                stagnant_rounds = 0
                did_per_file_repair = False
                for _compile_round in range(1, 6):
                    _emit(
                        f"[Build {plan.job_id}] {ms.id} configs clean -> running direct Gradle compile"
                        + (f" (round {_compile_round}/5)..." if _compile_round > 1 else "...")
                    )
                    if heavy_cmd_runner is not None:
                        d_code, d_out = await heavy_cmd_runner(
                            direct_cmd, root, f"{ms.id} Gradle compile", delivery_hooks["wants_kde_connect"]
                        )
                    else:
                        d_res = await execute_tool(
                            "run_command",
                            {"command": direct_cmd, "timeout_s": 600},
                            root,
                            memory=memory,
                            sandbox_mode=sandbox_mode,
                        )
                        d_code = 0 if d_res.ok else 1
                        d_out = d_res.output
                    if d_code == 0:
                        apk_targets = [f for f in ms.files if f.endswith(".apk")]
                        apks_ok = (
                            all((root / f).is_file() and (root / f).stat().st_size > 0 for f in apk_targets)
                            if apk_targets
                            else any(p.is_file() and p.stat().st_size > 0 for p in root.glob("app/build/outputs/apk/debug/*.apk"))
                        )
                        src_ok = True
                        if expected_src:
                            s_rep = await asyncio.to_thread(audit_workspace_files, root, expected_src)
                            src_ok = bool(s_rep.ok)
                        if apks_ok and src_ok:
                            milestone_ok = True
                            files_clean_so_far = True
                            _emit(f"[Build {plan.job_id}] {ms.id} Gradle compile succeeded on round {_compile_round} -> marking done.")
                        break

                    pre_rec_obj = build_error_receipt("run_command", d_out, exit_code=d_code)
                    pre_rec = format_error_receipt(pre_rec_obj)
                    diag_txt = extract_compiler_diagnostics(d_out, max_chars=4200)
                    last_cmd_receipt = pre_rec
                    full_ws_rep = await asyncio.to_thread(audit_workspace_files, root)
                    broken_files = _group_compiler_errors_by_file(d_out, root, full_ws_rep)
                    cur_err_total = sum(len(errs) for _p, _l, errs in broken_files)
                    if prev_err_total is not None and cur_err_total >= prev_err_total:
                        stagnant_rounds += 1
                    else:
                        stagnant_rounds = 0
                    prev_err_total = cur_err_total

                    if broken_files and _compile_round < 5 and stagnant_rounds < 2:
                        _emit(
                            f"[Build {plan.job_id}] {ms.id} compile round {_compile_round} failed (exit {d_code}) -> "
                            f"running fast per-file repair across {len(broken_files)} file(s)..."
                        )
                        any_file_modified = False
                        for f_idx, (bfp, hit_lines, err_lines) in enumerate(broken_files[:8], 1):
                            rel_bfp = str(bfp.relative_to(root))
                            _record_file_state(bfp, file_state)
                            checkpoint.track(bfp)
                            try:
                                lines_bfp = bfp.read_text(encoding="utf-8", errors="replace").splitlines()
                            except OSError:
                                continue
                            if len(lines_bfp) <= 260 or (len(err_lines) >= 6 and len(lines_bfp) <= 380):
                                file_body = "\n".join(f"{i + 1}: {ln}" for i, ln in enumerate(lines_bfp))
                            else:
                                picked: set[int] = set(range(1, min(20, len(lines_bfp)) + 1))
                                for hl in hit_lines[:12]:
                                    for j in range(max(1, hl - 18), min(len(lines_bfp), hl + 18) + 1):
                                        picked.add(j)
                                file_body = "\n".join(f"{i}: {lines_bfp[i - 1]}" for i in sorted(picked))
                            if len(file_body) > 11000:
                                file_body = file_body[:11000] + "\n... (truncated)"

                            action_hint = (
                                "Call write_file(path=..., content=...) once to rewrite this entire file cleanly with ALL errors fixed."
                                if len(err_lines) >= 4
                                else "Call edit_file (use replace_all=true for repeated tokens), multi_edit, or write_file to fix ALL errors in this file."
                            )
                            hints_block = _targeted_repair_hints(err_lines)
                            api_block = _extract_sibling_api_hints(err_lines, bfp, root)
                            repair_msgs: list[dict[str, Any]] = [
                                {
                                    "role": "system",
                                    "content": (
                                        "You are Baymax Code Fixer. Fix ALL listed compiler/lint errors in the SINGLE target file "
                                        "using write_file, edit_file (set replace_all=true for repeated tokens), or multi_edit. "
                                        "Keep existing package/class/function names intact. Output ONLY tool call(s), no prose."
                                    ),
                                },
                                {
                                    "role": "user",
                                    "content": (
                                        f"Target file: {rel_bfp}\n"
                                        f"Compiler/lint errors in this file ({len(err_lines)}):\n"
                                        + "\n".join(f"- {e}" for e in err_lines[:20])
                                        + "\n"
                                        + hints_block
                                        + api_block
                                        + f"\n{action_hint}\n\n"
                                        + f"Current file content (pre-read in session — edit directly):\n{file_body}"
                                    ),
                                },
                            ]
                            _emit(f"  · {ms.id} repair [{f_idx}/{len(broken_files)}] {rel_bfp} ({len(err_lines)} err)")
                            for _ftry in range(2):
                                ft0 = time.perf_counter()
                                f_label = "reading file"
                                f_stop = asyncio.Event()
                                f_content_parts: list[str] = []
                                f_tool_calls: list[dict[str, Any]] = []

                                async def _f_hb() -> None:
                                    if on_progress is None:
                                        return
                                    while not f_stop.is_set():
                                        el = time.perf_counter() - ft0
                                        on_progress(
                                            f"Stage 4 · {ms.id} repair [{f_idx}/{len(broken_files)}] {bfp.name} · {f_label} ({el:.0f}s)"
                                        )
                                        try:
                                            await asyncio.wait_for(f_stop.wait(), timeout=1.0)
                                        except TimeoutError:
                                            continue

                                f_hb_task = asyncio.create_task(_f_hb()) if on_progress is not None else None
                                try:
                                    async with governor.inference_lock:
                                        async with contextlib.aclosing(
                                            client.stream_chat(
                                                model=model,
                                                messages=repair_msgs,
                                                thinking_level="off",
                                                tools=_REPAIR_TOOL_SCHEMAS,
                                                temperature=0.15 if _ftry == 0 else 0.3,
                                                max_tokens=4096,
                                            )
                                        ) as f_stream:
                                            async for ev in f_stream:
                                                if ev.kind == "content":
                                                    f_content_parts.append(ev.text)
                                                    f_label = f"responding ({sum(len(x) for x in f_content_parts)}c)"
                                                elif ev.kind == "tool_delta":
                                                    td_path = str((ev.timings or {}).get("path") or ev.text or "tool")
                                                    td_chars = int((ev.usage or {}).get("chars") or 0)
                                                    f_label = f"writing {td_path} ({td_chars}c)"
                                                elif ev.kind == "tool_calls":
                                                    f_tool_calls = ev.tool_calls
                                                elif ev.kind == "usage" and ev.usage:
                                                    governor.stats.record(
                                                        prompt_tokens=ev.usage.get("prompt_tokens"),
                                                        completion_tokens=ev.usage.get("completion_tokens"),
                                                    )
                                finally:
                                    f_stop.set()
                                    if f_hb_task is not None:
                                        f_hb_task.cancel()
                                        with contextlib.suppress(asyncio.CancelledError):
                                            await f_hb_task
                                    if on_progress is not None:
                                        on_progress("")

                                f_txt = "".join(f_content_parts).strip()
                                if not f_tool_calls and ("<tool_call" in f_txt.lower() or "</tool_call" in f_txt.lower()):
                                    _cl, rec_tcs = recover_tool_calls_from_text(f_txt)
                                    if rec_tcs:
                                        f_tool_calls = rec_tcs
                                if not f_tool_calls:
                                    break

                                repair_msgs.append({"role": "assistant", "content": f_txt or None, "tool_calls": f_tool_calls})
                                wrote_this_try = False
                                had_tool_err = False
                                for tc in f_tool_calls:
                                    fn = tc.get("function") or {}
                                    t_name = str(fn.get("name") or "")
                                    p_args, p_err = repair_tool_json_args(fn.get("arguments") or "{}")
                                    if p_err or p_args is None:
                                        out_txt = p_err or "Error: invalid JSON args"
                                        had_tool_err = True
                                    else:
                                        dec = policy.check(t_name, p_args)
                                        if dec == "deny":
                                            out_txt = f"Denied `{t_name}` by active policy."
                                            had_tool_err = True
                                        elif dec == "ask" and approve_fn is None:
                                            out_txt = f"Permission required for `{t_name}`."
                                            had_tool_err = True
                                        else:
                                            if dec == "ask" and approve_fn is not None:
                                                ok_a, why = await approve_fn(t_name, p_args)
                                                if not ok_a:
                                                    out_txt = why or f"Denied `{t_name}`."
                                                    had_tool_err = True
                                                    repair_msgs.append({"role": "tool", "tool_call_id": tc["id"], "name": t_name, "content": out_txt})
                                                    continue
                                            res = await execute_tool(
                                                t_name, p_args, root, memory=memory,
                                                undo_stack=undo_stack, file_state=file_state,
                                                sandbox_mode=sandbox_mode,
                                            )
                                            out_txt = res.output
                                            if res.ok and t_name in ("write_file", "edit_file", "multi_edit"):
                                                wrote_this_try = True
                                                any_file_modified = True
                                            elif not res.ok:
                                                had_tool_err = True
                                            _emit(f"    -> {t_name} {bfp.name}: {'ok' if res.ok else res.summary}")
                                    repair_msgs.append({"role": "tool", "tool_call_id": tc["id"], "name": t_name, "content": out_txt})

                                if _ftry == 0:
                                    try:
                                        new_txt = bfp.read_text(encoding="utf-8", errors="replace")
                                        rem_warns = fast_static_file_lint(bfp, new_txt, root=root)
                                    except OSError:
                                        rem_warns = []
                                    if wrote_this_try and not had_tool_err and not rem_warns:
                                        break
                                    if rem_warns and _ftry == 0:
                                        repair_msgs.append(
                                            {
                                                "role": "user",
                                                "content": (
                                                    "Static lint warnings remain in this file:\n"
                                                    + "\n".join(f"- {w}" for w in rem_warns[:8])
                                                    + "\nFix all remaining issues now with edit_file or write_file."
                                                ),
                                            }
                                        )

                        if any_file_modified:
                            did_per_file_repair = True
                            continue

                    if did_per_file_repair and max_steps_per_milestone is None:
                        step_limit = min(step_limit, 6)
                    _emit(
                        f"[Build {plan.job_id}] {ms.id} direct Gradle compile failed (exit {d_code}) -> "
                        "handing concise diagnostics to Stage 4 loop."
                    )
                    base_prompt = re.sub(
                        r"\nPrior Failure Receipt \(fix this root cause first\):\n.*?(?=\nMilestone Task \()",
                        "\n",
                        str(milestone_msgs[1]["content"]),
                        flags=re.DOTALL,
                    )
                    milestone_msgs[1]["content"] = (
                        base_prompt
                        + f"\n[Direct Gradle Compile Failed (exit {d_code}) — fix remaining error(s), then re-run `./gradlew assembleDebug --no-daemon`:]\n"
                        + f"{pre_rec}\n{diag_txt}\n"
                    )
                    break

            for _step in range(0 if milestone_ok else step_limit):
                cur_budget = governor.current_budget()
                if sum(len(json.dumps(m, default=str)) for m in milestone_msgs) > cur_budget.max_context_chars:
                    milestone_msgs, n_pruned = prune_stale_tool_outputs(
                        milestone_msgs, keep_last_tools=cur_budget.keep_recent_tools
                    )
                    if n_pruned:
                        governor.stats.pruned_tool_msgs += n_pruned

                if _step == 0 or need_repair_think:
                    eff_think = governor.clamp_thinking("low", cur_budget)
                else:
                    eff_think = "off"
                need_repair_think = False

                content_parts: list[str] = []
                tool_calls: list[dict[str, Any]] = []
                t0 = time.perf_counter()
                first_t: float | None = None
                usage: dict[str, int] = {}
                r_chars = 0
                c_chars = 0

                for _try in range(2):
                    try_think = eff_think if _try == 0 else "off"
                    content_parts = []
                    tool_calls = []
                    usage = {}
                    r_chars = 0
                    c_chars = 0
                    think_overflow = False
                    last_prog = 0.0
                    active_label = "reading prompt"
                    hb_stop = asyncio.Event()

                    async def _heartbeat() -> None:
                        if on_progress is None:
                            return
                        while not hb_stop.is_set():
                            el = time.perf_counter() - t0
                            on_progress(f"Stage 4 · {ms.id} step {_step + 1} · {active_label} ({el:.0f}s)")
                            try:
                                await asyncio.wait_for(hb_stop.wait(), timeout=1.0)
                            except TimeoutError:
                                continue

                    hb_task = asyncio.create_task(_heartbeat()) if on_progress is not None else None
                    step_max_tokens = (
                        max(3200, int(cur_budget.default_max_tokens))
                        if cur_budget.default_max_tokens is not None
                        else 4096
                    )
                    try:
                        async with governor.inference_lock:
                            async with contextlib.aclosing(
                                client.stream_chat(
                                    model=model,
                                    messages=milestone_msgs,
                                    thinking_level=try_think,
                                    tools=_STAGE4_TOOL_SCHEMAS,
                                    temperature=step_temperature,
                                    max_tokens=step_max_tokens,
                                )
                            ) as stream:
                                async for ev in stream:
                                    if first_t is None and ev.kind in ("reasoning", "content", "tool_delta"):
                                        first_t = time.perf_counter()
                                    if ev.kind == "reasoning":
                                        r_chars += len(ev.text)
                                        active_label = f"thinking ({r_chars}c)"
                                        if (
                                            _try == 0
                                            and try_think != "off"
                                            and r_chars > _STAGE4_THINK_CHAR_CAP
                                            and not content_parts
                                            and not tool_calls
                                        ):
                                            think_overflow = True
                                            break
                                    elif ev.kind == "content":
                                        content_parts.append(ev.text)
                                        c_chars += len(ev.text)
                                        active_label = f"responding ({c_chars}c)"
                                    elif ev.kind == "tool_delta":
                                        td_path = str((ev.timings or {}).get("path") or ev.text or "tool")
                                        td_chars = int((ev.usage or {}).get("chars") or 0)
                                        td_lines = int((ev.usage or {}).get("lines") or 0)
                                        line_bit = f"/{td_lines}L" if td_lines else ""
                                        active_label = f"writing {td_path} ({td_chars}c{line_bit})"
                                    elif ev.kind == "tool_calls":
                                        tool_calls = ev.tool_calls
                                    elif ev.kind == "usage" and ev.usage:
                                        usage.update(ev.usage)
                                    if on_progress is not None:
                                        now = time.perf_counter()
                                        if now - last_prog >= 0.4:
                                            last_prog = now
                                            on_progress(f"Stage 4 · {ms.id} step {_step + 1} · {active_label} ({now - t0:.0f}s)")
                    finally:
                        hb_stop.set()
                        if hb_task is not None:
                            hb_task.cancel()
                            with contextlib.suppress(asyncio.CancelledError):
                                await hb_task
                        if on_progress is not None:
                            on_progress("")

                    if _try == 0 and (
                        think_overflow
                        or (try_think != "off" and not "".join(content_parts).strip() and not tool_calls and r_chars > 0)
                    ):
                        _emit(f"[Build {plan.job_id}] {ms.id} step {_step + 1} thinking overflow ({r_chars}c) -> retrying with effort=off")
                        continue
                    break

                governor.stats.record(
                    prompt_tokens=usage.get("prompt_tokens"),
                    completion_tokens=usage.get("completion_tokens"),
                    ttft_s=(first_t - t0) if first_t else None,
                )
                content_txt = "".join(content_parts).strip()
                if not tool_calls and ("<tool_call" in content_txt.lower() or "</tool_call" in content_txt.lower()):
                    cleaned_txt, recovered_tcs = recover_tool_calls_from_text(content_txt)
                    if recovered_tcs:
                        tool_calls = recovered_tcs
                        content_txt = cleaned_txt
                        _emit(
                            f"[Build {plan.job_id}] {ms.id} recovered {len(recovered_tcs)} complete tool call(s) from partial output"
                        )
                    else:
                        milestone_msgs.append({"role": "assistant", "content": "(truncated tool call discarded)"})
                        if repair_attempts < 2:
                            repair_attempts += 1
                            missing_now = [f for f in expected_src if not (root / f).is_file()]
                            next_target = missing_now[0] if missing_now else (ms.files[0] if ms.files else "the next file")
                            _emit(
                                f"[Build {plan.job_id}] {ms.id} step {_step + 1} truncated tool call discarded "
                                f"(text={c_chars}c) -> nudging single-file write on {next_target} ({repair_attempts}/2)"
                            )
                            milestone_msgs.append(
                                {
                                    "role": "user",
                                    "content": (
                                        f"Your previous `<tool_call>` was truncated or failed to parse. "
                                        f"Write ONLY ONE file in this turn: call write_file(path={json.dumps(next_target)}, content=...) "
                                        f"alone, concisely, with no other tool calls in this turn."
                                    ),
                                }
                            )
                            step_temperature = 0.35
                            continue
                else:
                    assistant_msg: dict[str, Any] = {"role": "assistant", "content": content_txt or None}
                    if tool_calls:
                        assistant_msg["tool_calls"] = tool_calls
                    milestone_msgs.append(assistant_msg)

                if tool_calls:
                    step_temperature = 0.15
                    ran_heavy_compile_ok = False
                    for tc in tool_calls:
                        fn = tc.get("function") or {}
                        t_name = str(fn.get("name") or "")
                        p_args, p_err = repair_tool_json_args(fn.get("arguments") or "{}")
                        if p_err or p_args is None:
                            out_txt = p_err or "Error: invalid JSON args"
                        else:
                            if t_name in ("write_file", "edit_file", "multi_edit") and p_args.get("path"):
                                track_p = (root / str(p_args["path"])).resolve()
                                if track_p == root or str(track_p).startswith(str(root) + "/"):
                                    checkpoint.track(track_p)
                            decision = policy.check(t_name, p_args)
                            if decision == "deny":
                                out_txt = f"Denied `{t_name}` by active policy."
                            elif decision == "ask":
                                if approve_fn is not None:
                                    ok_appr, deny_reason = await approve_fn(t_name, p_args)
                                    if not ok_appr:
                                        out_txt = deny_reason or f"Denied `{t_name}` by user."
                                    else:
                                        is_heavy_call = (
                                            t_name in ("run_command", "run_checks")
                                            and is_heavy_gradle_compile(str(p_args.get("command") or ""))
                                        )
                                        if heavy_cmd_runner is not None and is_heavy_call:
                                            h_code, h_out = await heavy_cmd_runner(
                                                str(p_args["command"]), root, f"{ms.id} Gradle compile", delivery_hooks["wants_kde_connect"]
                                            )
                                            from .tools import ToolResult as _TR
                                            res = _TR(ok=(h_code == 0), summary=f"exit {h_code}", output=f"exit_code: {h_code}\n{h_out}")
                                        else:
                                            res = await execute_tool(
                                                t_name,
                                                p_args,
                                                root,
                                                memory=memory,
                                                undo_stack=undo_stack,
                                                file_state=file_state,
                                                sandbox_mode=sandbox_mode,
                                            )
                                        if is_heavy_call and res.ok:
                                            ran_heavy_compile_ok = True
                                        out_txt = res.output
                                        if t_name in ("run_command", "run_checks") and not res.ok:
                                            cmd_rec = format_error_receipt(build_error_receipt(t_name, res.output))
                                            last_cmd_receipt = cmd_rec
                                            out_txt = f"{cmd_rec}\n{extract_compiler_diagnostics(res.output, max_chars=4200)}"
                                        tgt = str(p_args.get("path") or p_args.get("command") or "")[:60]
                                        err_bit = "" if res.ok else f" | {' '.join(res.output.split())[:180]}"
                                        _emit(f"  · {ms.id} {t_name} {tgt} -> {'ok' if res.ok else res.summary}{err_bit}")
                                else:
                                    out_txt = f"Permission required for `{t_name}` under mode `{policy.mode.value}`."
                                    _emit(f"  · {ms.id} {t_name} -> blocked (needs approval under {policy.mode.value})")
                            else:
                                is_heavy_call = (
                                    t_name in ("run_command", "run_checks")
                                    and is_heavy_gradle_compile(str(p_args.get("command") or ""))
                                )
                                if heavy_cmd_runner is not None and is_heavy_call:
                                    h_code, h_out = await heavy_cmd_runner(
                                        str(p_args["command"]), root, f"{ms.id} Gradle compile", delivery_hooks["wants_kde_connect"]
                                    )
                                    from .tools import ToolResult as _TR
                                    res = _TR(ok=(h_code == 0), summary=f"exit {h_code}", output=f"exit_code: {h_code}\n{h_out}")
                                else:
                                    res = await execute_tool(
                                        t_name,
                                        p_args,
                                        root,
                                        memory=memory,
                                        undo_stack=undo_stack,
                                        file_state=file_state,
                                        sandbox_mode=sandbox_mode,
                                    )
                                if is_heavy_call and res.ok:
                                    ran_heavy_compile_ok = True
                                out_txt = res.output
                                if t_name in ("run_command", "run_checks") and not res.ok:
                                    cmd_rec = format_error_receipt(build_error_receipt(t_name, res.output))
                                    last_cmd_receipt = cmd_rec
                                    out_txt = f"{cmd_rec}\n{extract_compiler_diagnostics(res.output, max_chars=4200)}"
                                tgt = str(p_args.get("path") or p_args.get("command") or "")[:60]
                                err_bit = "" if res.ok else f" | {' '.join(res.output.split())[:180]}"
                                _emit(f"  · {ms.id} {t_name} {tgt} -> {'ok' if res.ok else res.summary}{err_bit}")
                        milestone_msgs.append({"role": "tool", "tool_call_id": tc["id"], "name": t_name, "content": out_txt})
                    wrote_or_ran = any(
                        str((tc.get("function") or {}).get("name") or "") not in _READONLY_BUILD_TOOLS
                        for tc in tool_calls
                    )
                    if wrote_or_ran:
                        consecutive_readonly_steps = 0
                        if is_heavy_ms:
                            if ran_heavy_compile_ok:
                                arts_ok = (
                                    all((root / f).is_file() and (root / f).stat().st_size > 0 for f in artifact_targets)
                                    if artifact_targets
                                    else True
                                )
                                if arts_ok:
                                    rep_all = await asyncio.to_thread(audit_workspace_files, root, plan.all_files())
                                    if rep_all.ok:
                                        files_clean_so_far = True
                                        _emit(
                                            f"[Build {plan.job_id}] {ms.id} heavy compile passed & all artifacts verified "
                                            f"on step {_step + 1} -> auto-completing milestone."
                                        )
                                        milestone_ok = True
                                        break
                        elif expected_src and all(
                            (root / f).is_file() and (root / f).stat().st_size > 0 for f in expected_src
                        ):
                            done_now, rep_now = await _check_milestone_complete()
                            if rep_now.ok and rep_now.files_checked > 0:
                                files_clean_so_far = True
                            if done_now:
                                _emit(
                                    f"[Build {plan.job_id}] {ms.id} all {len(expected_src)} target files written & verified "
                                    f"on step {_step + 1} -> auto-completing milestone."
                                )
                                milestone_ok = True
                                break
                    else:
                        missing_now = [f for f in expected_src if not (root / f).is_file()]
                        if missing_now:
                            consecutive_readonly_steps += 1
                            if consecutive_readonly_steps >= 2 and (_step + 1) < step_limit:
                                _emit(
                                    f"[Build {plan.job_id}] {ms.id} read-only loop ({consecutive_readonly_steps} steps) -> "
                                    f"nudging write_file on {missing_now[0]}"
                                )
                                milestone_msgs.append(
                                    {
                                        "role": "user",
                                        "content": (
                                            f"[Loop guard] Stop calling list_dir/read_file. These {len(missing_now)} target files still do not exist: "
                                            f"{', '.join(missing_now)}. Call write_file(path={json.dumps(missing_now[0])}, content=...) in your very next response."
                                        ),
                                    }
                                )
                    if _step + 1 >= step_limit:
                        hit_step_limit = True
                    continue

                _emit(f"[Build {plan.job_id}] {ms.id} step {_step + 1} ended without tool calls (think={r_chars}c, text={c_chars}c)")

                # Milestone prose completed -> check missing files first, then Calibration Gate.
                missing_now = [f for f in expected_src if not (root / f).is_file()]
                report = await asyncio.to_thread(audit_workspace_files, root, ms.files)
                if report.ok and report.files_checked > 0:
                    files_clean_so_far = True
                elif not report.ok:
                    files_clean_so_far = False
                verify_fail = ""
                if missing_now:
                    last_calibration_ok = False
                    issues = (
                        f"[missing_files] {len(missing_now)}/{len(expected_src)} target files do not exist yet: "
                        f"{', '.join(missing_now)}. Call write_file on `{missing_now[0]}` now (do NOT list_dir or read_file missing files)."
                    )
                    need_repair_think = False
                else:
                    last_calibration_ok = bool(report.ok)
                    if report.ok and ms.verify_cmd:
                        if heavy_cmd_runner is not None and is_heavy_gradle_compile(ms.verify_cmd):
                            v_code, v_out = await heavy_cmd_runner(
                                ms.verify_cmd, root, f"{ms.id} Gradle compile", delivery_hooks["wants_kde_connect"]
                            )
                            if v_code != 0:
                                verify_fail = (
                                    f"0/1 gates passed | failed: {ms.id}(exit={v_code}!=expected:0)\n"
                                    f"[{ms.id}]\n{extract_compiler_diagnostics(v_out, max_chars=4200)}"
                                )
                        else:
                            gate_rep = await asyncio.to_thread(
                                verify_gates,
                                root,
                                [GateSpec(id=ms.id, cmd=ms.verify_cmd, expect_exit=0)],
                                sandbox_mode=sandbox_mode,
                            )
                            if not gate_rep.all_passed:
                                verify_fail = gate_rep.summary() + "\n" + "\n".join(
                                    f"[{r.id}] {r.output_tail}" for r in gate_rep.results if not r.passed and r.output_tail
                                )

                    if report.ok and not verify_fail:
                        milestone_ok = True
                        break

                    issues = report.format_issues() if not report.ok else verify_fail
                    need_repair_think = True
                last_failure_text = issues
                rec_ref: str | None = None
                if len(issues) >= 500 and memory.kb is not None and hasattr(memory.kb, "put_ccr_blob"):
                    import hashlib as _hl

                    dig = _hl.sha256(issues.encode("utf-8", errors="replace")).hexdigest()
                    try:
                        rec_ref = str(memory.kb.put_ccr_blob(f"ccr:{dig[:10]}", "run_command", issues, dig))
                    except Exception:
                        rec_ref = None
                ms_receipt = format_error_receipt(build_error_receipt("run_command", issues, ref_id=rec_ref))
                attempt_receipt = ms_receipt
                ms.last_error_receipt = ms_receipt
                repair_attempts += 1
                if repair_attempts > 2:
                    break
                _emit(f"[Build {plan.job_id}] {ms.id} calibration failed (repair {repair_attempts}/2):\n{issues[:240]}")
                milestone_msgs.append(
                    {
                        "role": "user",
                        "content": (
                            f"[Calibration gate failed on `{ms.id}`. Fix ALL issues below completely with zero placeholders:]\n"
                            f"{ms_receipt}\n{issues[:1200]}"
                        ),
                    }
                )

            if not milestone_ok and hit_step_limit:
                done_end, rep_end = await _check_milestone_complete()
                if rep_end.ok and rep_end.files_checked > 0:
                    files_clean_so_far = True
                if done_end:
                    milestone_ok = True
                    _emit(f"[Build {plan.job_id}] {ms.id} passed calibration & verify gate at step limit -> marking done.")

            if milestone_ok:
                ms.status = "done"
                ms.last_error_receipt = ""
                ms.notes = ""
                plan.save(tasks_root)
                completed.append(ms.id)
                await asyncio.to_thread(memory.kb.index_path, root)
                _emit(f"[Build {plan.job_id}] {ms.id} calibrated & verified cleanly.")
                if delivery_hooks["wants_phase_md"]:
                    pr = _write_phase_report(root, plan, ms_idx, ms, "passed")
                    phase_reports.append(str(pr.relative_to(root)))
                    _emit(f"  · wrote phase report `{pr.name}`")
                if delivery_hooks["wants_kde_connect"]:
                    dev_id = await asyncio.to_thread(_find_kdeconnect_device)
                    if dev_id:
                        await _run_delivery_cmd(
                            f"kdeconnect-cli -d {json.dumps(dev_id)} --ping-msg {json.dumps(f'Phase {ms_idx} ({ms.id}: {ms.title}) completed!')}",
                            f"ping phase {ms_idx}",
                        )
                        if delivery_hooks["wants_send_md"] and phase_reports:
                            latest_md = str((root / phase_reports[-1]).resolve())
                            await _run_delivery_cmd(
                                f"kdeconnect-cli -d {json.dumps(dev_id)} --share {json.dumps(latest_md)}",
                                f"share {Path(latest_md).name}",
                            )
                    else:
                        _emit(f"  · KDE Connect: no reachable paired phone found (skipped phase {ms_idx} ping/share)")
            else:
                # If we haven't already confirmed valid files, audit now so syntactically valid
                # partial progress is preserved for `/resume-build` instead of wiped!
                if not files_clean_so_far:
                    end_report = await asyncio.to_thread(audit_workspace_files, root, ms.files)
                    files_clean_so_far = bool(end_report.ok and end_report.files_checked > 0)
                # Roll back only when static calibration failed (broken syntax/stubs/imports or 0 valid files);
                # preserve valid written files on missing_files/verify_cmd/step-limit stops so /resume-build progresses!
                if not files_clean_so_far:
                    checkpoint.rollback()
                    rb_note = "rolled back invalid/stub milestone changes cleanly."
                else:
                    rb_note = "kept valid calibrated files on disk for `/resume-build`."
                ms.status = "failed"
                fallback_err = (
                    f"Hit step limit ({step_limit}/{step_limit}) while calling tools before reaching calibration."
                    if hit_step_limit
                    else (last_failure_text or f"Milestone {ms.id} did not pass calibration.")
                )
                ms.last_error_receipt = (
                    attempt_receipt
                    or (
                        f"{format_error_receipt(build_error_receipt('run_command', fallback_err))}\n{last_cmd_receipt}"
                        if (hit_step_limit and last_cmd_receipt)
                        else format_error_receipt(build_error_receipt("run_command", fallback_err))
                    )
                )
                plan.stage = "blocked"
                plan.save(tasks_root)
                failed.append(ms.id)
                _emit(f"[Build {plan.job_id}] {ms.id} failed -> {rb_note}")

        # Stage 5: hard non-LLM integration calibration & declared deliverable artifact check.
        artifacts_verified: list[str] = []
        artifacts_missing: list[str] = []
        goldfish_verdict: dict[str, Any] | None = None
        all_ok = (
            len(failed) == 0
            and len(skipped) == 0
            and len(completed) == len(plan.milestones)
            and all(m.status == "done" for m in plan.milestones)
        )
        if all_ok:
            plan.stage = "verify"
            plan.save(tasks_root)
            final_report = await asyncio.to_thread(audit_workspace_files, root, plan.all_files())
            all_ok = final_report.ok
            if plan.expected_artifacts:
                artifacts_verified, artifacts_missing = verify_expected_artifacts(root, plan.expected_artifacts)
                if artifacts_missing:
                    all_ok = False
                    for art in artifacts_missing:
                        msg = f"Expected artifact missing or empty: `{art}`"
                        if msg not in plan.hard_blockers:
                            plan.hard_blockers.append(msg)
            # Stage 6: optional blind Goldfish review + final state persist.
            if run_goldfish and all_ok:
                try:
                    file_dig = "\n".join(
                        f"=== {rel} ===\n{(root / rel).read_text(encoding='utf-8', errors='replace')[:600]}"
                        for rel in plan.all_files()[:6]
                        if (root / rel).is_file()
                    )
                    if file_dig:
                        goldfish_verdict = await run_goldfish_review(
                            spec_or_goal=plan.goal,
                            diff_digest=file_dig,
                            gates=[],
                            client=client,
                            model=model,
                            inference_lock=governor.inference_lock,
                        )
                except Exception:
                    goldfish_verdict = None
            plan.stage = "done" if all_ok else "blocked"
            plan.save(tasks_root)
            if all_ok and delivery_hooks["wants_kde_connect"]:
                dev_id = await asyncio.to_thread(_find_kdeconnect_device)
                if dev_id:
                    await _run_delivery_cmd(
                        f"kdeconnect-cli -d {json.dumps(dev_id)} --ping-msg {json.dumps(f'{plan.title} COMPLETE!')}",
                        "final ping",
                    )
                    if delivery_hooks["wants_send_apk"]:
                        apk_matches = [
                            p for p in root.glob("**/*.apk") if p.is_file() and p.stat().st_size > 0
                        ]
                        if apk_matches:
                            best_apk = max(apk_matches, key=lambda p: p.stat().st_mtime)
                            await _run_delivery_cmd(
                                f"kdeconnect-cli -d {json.dumps(dev_id)} --share {json.dumps(str(best_apk.resolve()))}",
                                f"share {best_apk.name}",
                            )
            if all_ok:
                memory.kb.upsert_episode(
                    title=f"Built {plan.title}",
                    problem=plan.goal,
                    fix=f"Completed {len(completed)} milestones across {len(plan.all_files())} files cleanly.",
                    files=plan.all_files()[:10],
                    tags=["build", "calibrated"],
                )
        return {
            "ok": all_ok,
            "stage": plan.stage,
            "job_id": plan.job_id,
            "completed": completed,
            "failed": failed,
            "skipped": skipped,
            "total_milestones": len(plan.milestones),
            "tooling_resolved": tooling_resolved,
            "tooling_missing": tooling_missing,
            "artifacts_verified": artifacts_verified,
            "artifacts_missing": artifacts_missing,
            "phase_reports": phase_reports,
            "blueprint_repairs": plan_repairs,
            "error_receipts": {m.id: m.last_error_receipt for m in plan.milestones if m.last_error_receipt},
            "hard_blockers": list(plan.hard_blockers),
            "goldfish": goldfish_verdict,
            "plan_path": str(tasks_root / plan.job_id / "plan.json"),
            "env_path": str(tasks_root / plan.job_id / "env.json"),
            "trace_path": str(trace_file),
        }
    finally:
        policy.autonomous_local = prev_auto
