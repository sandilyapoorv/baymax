"""Permission policy and approval tracking for local device tools."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Literal

Decision = Literal["allow", "ask", "deny"]


class PermissionMode(str, Enum):
    """How tool execution permissions are handled."""

    ASK = "ask"
    AUTO_READ = "auto-read"
    AUTO_EDIT = "auto-edit"
    YOLO = "yolo"

    @classmethod
    def cycle_order(cls) -> tuple["PermissionMode", ...]:
        return (cls.ASK, cls.AUTO_READ, cls.AUTO_EDIT, cls.YOLO)

    def next_mode(self) -> "PermissionMode":
        order = self.cycle_order()
        idx = order.index(self)
        return order[(idx + 1) % len(order)]


READ_ONLY_TOOLS = frozenset(
    {
        "read_file",
        "read_symbol",
        "find_references",
        "list_dir",
        "search_files",
        "system_info",
        "system_logs",
        "recall_memory",
        "kb_search",
        "kb_index",
        "retrieve_raw",
        "repo_map",
        "load_tools",
        "web_search",
        "fetch_url",
        "web_research",
    }
)
EDIT_TOOLS = frozenset({"write_file", "edit_file", "edit_symbol", "multi_edit", "remember_fact", "save_lesson"})
_SKILLS_DIR = (Path(__file__).resolve().parents[2] / "skills").resolve()
_SKILL_REL_RE = re.compile(r"^skills/[a-z0-9_-]+\.md$", re.IGNORECASE)


def _is_within(path: Path, root: Path) -> bool:
    """Return True if `path` resolves inside `root`."""
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


_PRIVILEGED_OR_DANGEROUS_RE = re.compile(
    r"(?:^|[;&|]\s*)(?:sudo|su|pkexec|doas|dd|mkfs|fdisk|parted|sfdisk|shutdown|reboot|poweroff|systemctl|dnf|yum|apt|apt-get|rpm|flatpak\s+(?:install|uninstall|remove))\b|"
    r"\brm\s+-[a-z]*r[a-z]*f?\s+(?:/\s*$|/\*|~(?:\s|$)|\$HOME(?:\s|$)|\.\./)|"
    r"\bchmod\s+-R\s+777\b|"
    r"\|\s*(?:ba)?sh\b|"
    r">\s*/(?:etc|usr|boot|lib|lib64|var|sbin|bin)/|"
    r"\bgit\s+(?:push|reset\s+--hard|clean\s+-[a-z]*f)",
    re.IGNORECASE,
)
_SAFE_LOCAL_INSTALL_BINS = frozenset(
    {
        "mkdir",
        "touch",
        "ln",
        "unzip",
        "tar",
        "curl",
        "wget",
        "pip",
        "pip3",
        "uv",
        "npm",
        "pnpm",
        "yarn",
        "npx",
        "cargo",
        "go",
        "gradle",
        "gradlew",
        "sdkmanager",
        "which",
        "command",
    }
)
_SAFE_AUTO_TURN_BINS = _SAFE_LOCAL_INSTALL_BINS | frozenset(
    {
        "ls",
        "find",
        "cat",
        "head",
        "tail",
        "wc",
        "grep",
        "rg",
        "stat",
        "file",
        "uname",
        "env",
        "pwd",
        "echo",
        "printf",
        "cp",
        "mv",
        "chmod",
        "python",
        "python3",
        "pytest",
        "node",
        "java",
        "javac",
        "kotlin",
        "kotlinc",
        "make",
        "cmake",
        "adb",
        "git",
        "jq",
        "sed",
        "awk",
        "sort",
        "uniq",
        "cut",
        "tee",
        "test",
        "[",
        "true",
        "false",
        "cd",
        "export",
        "source",
        "sha256sum",
        "gzip",
        "gunzip",
        "xz",
    }
)
_CMD_SPLIT_RE = re.compile(r"\s*(?:&&|\|\||[;|\n])\s*")


def _extract_segment_bin(segment: str) -> str:
    toks = segment.strip().split()
    i = 0
    while i < len(toks):
        tok = toks[i]
        if tok in ("env", "timeout", "nohup"):
            i += 1
            if tok == "timeout":
                while i < len(toks) and toks[i].startswith("-"):
                    i += 1
                if i < len(toks) and toks[i][:1].isdigit():
                    i += 1
            continue
        if "=" in tok and not tok.startswith(("-", "/")):
            i += 1
            continue
        return Path(tok).name.lower()
    return ""


def is_safe_local_install_command(cmd: str) -> bool:
    """Return True when every segment is a non-privileged local user-space install/setup command."""
    s = (cmd or "").strip()
    if not s or "`" in s or "$(" in s or _PRIVILEGED_OR_DANGEROUS_RE.search(s):
        return False
    # Only auto-allow `curl`/`wget` when they target user space or stdout-free download (not pipe-to-shell).
    segments = [seg for seg in _CMD_SPLIT_RE.split(s) if seg.strip()]
    if not segments:
        return False
    saw_install = False
    for seg in segments:
        b = _extract_segment_bin(seg)
        if not b:
            return False
        if b in ("python", "python3"):
            low = seg.lower()
            if "-m pip" in low or "-m venv" in low or "-m uv" in low:
                saw_install = True
                continue
            return False
        if b not in _SAFE_LOCAL_INSTALL_BINS:
            # Allow simple directory/file prep inside a multi-step local install chain.
            if b in ("cd", "export", "chmod", "cp", "mv", "ls", "test", "[", "echo", "java", "gradle"):
                continue
            return False
        if b in ("pip", "pip3", "uv", "npm", "pnpm", "yarn", "npx", "cargo", "go", "gradle", "gradlew", "sdkmanager", "curl", "wget", "tar", "unzip", "ln", "mkdir"):
            saw_install = True
    if not saw_install:
        return False
    # Prevent modifying system directories even without sudo.
    if re.search(r"(?:\s|[\"'=])/(?:etc|usr|boot|lib|lib64|sbin|bin|opt)(?:/|\s|$)", s):
        return False
    return True


def is_safe_autonomous_command(cmd: str) -> bool:
    """Return True when a command is safe for non-privileged autonomous execution (no sudo/destructive ops)."""
    s = (cmd or "").strip()
    if not s or "`" in s or _PRIVILEGED_OR_DANGEROUS_RE.search(s):
        return False
    segments = [seg for seg in _CMD_SPLIT_RE.split(s) if seg.strip()]
    if not segments:
        return False
    for seg in segments:
        b = _extract_segment_bin(seg)
        if not b or b not in _SAFE_AUTO_TURN_BINS:
            return False
        if b == "rm":
            return False
    if re.search(r"(?:\s|[\"'=])/(?:etc|usr|boot|lib|lib64|sbin|bin)(?:/|\s|$)", s):
        return False
    return True


def _is_safe_local_dest(raw_dest: str, cwd: Path) -> bool:
    txt = (raw_dest or "").strip()
    if not txt:
        return False
    cand = Path(txt).expanduser()
    if not cand.is_absolute():
        cand = cwd / cand
    resolved = cand.resolve()
    home_local = (Path.home() / ".local").resolve()
    tmp_root = Path("/tmp").resolve()
    return _is_within(resolved, cwd) or _is_within(resolved, home_local) or _is_within(resolved, tmp_root)


@dataclass
class ToolAccessPolicy:
    """Tracks tool enablement, permission mode, and per-session allow rules."""

    cwd: Path
    mode: PermissionMode = PermissionMode.AUTO_READ
    tools_enabled: bool = True
    autonomous_local: bool = False
    allowed_tools: set[str] = field(default_factory=set)
    allowed_cmd_prefixes: set[str] = field(default_factory=set)
    allowed_scopes: set[str] = field(default_factory=set)

    def set_cwd(self, new_cwd: Path) -> None:
        self.cwd = new_cwd.resolve()

    def _scope_key(self, tool_name: str, args: dict[str, Any]) -> str | None:
        if tool_name == "git_info":
            return f"git_info:{str(args.get('action') or '').strip().lower()}"
        if tool_name == "http_api":
            return f"http_api:{str(args.get('method') or 'GET').strip().upper()}"
        if tool_name == "spawn_worker":
            return f"spawn_worker:{str(args.get('mode') or 'read_only').strip().lower()}"
        if tool_name in ("read_file", "write_file", "edit_file", "edit_symbol", "multi_edit"):
            raw = str(args.get("path") or "").strip()
            in_ws = bool(raw and _is_within(Path(raw).expanduser() if Path(raw).expanduser().is_absolute() else self.cwd / raw, self.cwd))
            return f"{tool_name}:{'ws' if in_ws else 'ext'}"
        return None

    def allow_always(self, tool_name: str, args: dict[str, Any]) -> str:
        """Record a scoped session-wide allowance and return a short summary."""
        if tool_name == "run_command":
            cmd = str(args.get("command", "")).strip()
            prefix = cmd.split()[0] if cmd else ""
            if not prefix:
                return "ignored empty command"
            self.allowed_cmd_prefixes.add(prefix)
            return f"command prefix `{prefix}`"
        if sk := self._scope_key(tool_name, args):
            self.allowed_scopes.add(sk)
            return f"scoped rule `{sk}`"
        self.allowed_tools.add(tool_name)
        return f"tool `{tool_name}`"

    def clear_session_rules(self) -> None:
        self.allowed_tools.clear()
        self.allowed_cmd_prefixes.clear()
        self.allowed_scopes.clear()

    def check(self, tool_name: str, args: dict[str, Any]) -> Decision:
        """Decide whether a tool invocation should auto-run, ask, or be denied."""
        if not self.tools_enabled:
            return "deny"
        if self.mode == PermissionMode.YOLO:
            return "allow"
        if tool_name in self.allowed_tools:
            return "allow"
        if (sk := self._scope_key(tool_name, args)) and sk in self.allowed_scopes:
            if tool_name == "git_info" and str(args.get("ref") or "").strip().startswith("-"):
                return "ask"
            return "allow"

        if tool_name == "run_command":
            cmd = str(args.get("command", "")).strip()
            prefix = cmd.split()[0] if cmd else ""
            has_chaining = any(op in cmd for op in ("\n", "\r", "&", "||", ";", "|", "`", "$(", ">", "<"))
            if prefix and not has_chaining and prefix in self.allowed_cmd_prefixes:
                return "allow"
            if self.mode == PermissionMode.AUTO_EDIT and is_safe_local_install_command(cmd):
                return "allow"
            if self.autonomous_local and is_safe_autonomous_command(cmd):
                return "allow"
            return "ask"

        if tool_name == "job_status":
            action = str(args.get("action") or "list").strip().lower()
            if action in ("list", "tail") and self.mode in (PermissionMode.AUTO_READ, PermissionMode.AUTO_EDIT):
                return "allow"
            return "ask"

        if tool_name == "git_info":
            action = str(args.get("action") or "status").strip().lower()
            ref_s = str(args.get("ref") or "").strip()
            if action == "diff" and ref_s.startswith("-"):
                return "ask"
            in_ws = self._target_in_workspace(tool_name, args)
            if action in ("status", "diff", "log") and self.mode in (PermissionMode.AUTO_READ, PermissionMode.AUTO_EDIT) and in_ws:
                return "allow"
            if action == "checkpoint" and self.mode == PermissionMode.AUTO_EDIT and in_ws:
                return "allow"
            return "ask"

        if tool_name == "spawn_worker":
            mode = str(args.get("mode") or "read_only").strip().lower()
            if mode == "read_only" and self.mode in (PermissionMode.AUTO_READ, PermissionMode.AUTO_EDIT):
                return "allow"
            if mode == "edit" and self.mode == PermissionMode.AUTO_EDIT:
                return "allow"
            return "ask"

        if tool_name == "hf_hub":
            action = str(args.get("action") or "inspect").strip().lower()
            if action == "inspect" and self.mode in (PermissionMode.AUTO_READ, PermissionMode.AUTO_EDIT):
                return "allow"
            return "ask"

        if tool_name == "http_download":
            dest = str(args.get("dest") or args.get("destination") or args.get("output") or args.get("path") or "")
            if (self.mode == PermissionMode.AUTO_EDIT or self.autonomous_local) and _is_safe_local_dest(dest, self.cwd):
                return "allow"
            return "ask"

        if tool_name == "http_api":
            method = str(args.get("method") or "GET").strip().upper()
            if method in ("GET", "HEAD") and self.mode in (PermissionMode.AUTO_READ, PermissionMode.AUTO_EDIT):
                return "allow"
            return "ask"

        in_workspace = self._target_in_workspace(tool_name, args)
        if tool_name in READ_ONLY_TOOLS:
            if self.mode in (PermissionMode.AUTO_READ, PermissionMode.AUTO_EDIT) and (
                in_workspace or (tool_name == "read_file" and self._is_playbook_read(args))
            ):
                return "allow"
            return "ask"

        if tool_name in EDIT_TOOLS:
            if self.mode == PermissionMode.AUTO_EDIT and in_workspace:
                return "allow"
            return "ask"

        return "ask"

    def _target_in_workspace(self, tool_name: str, args: dict[str, Any]) -> bool:
        if tool_name == "system_info":
            return True
        raw_path = args.get("path")
        if raw_path is None or str(raw_path).strip() == "":
            return True
        candidate = Path(str(raw_path)).expanduser()
        if not candidate.is_absolute():
            candidate = self.cwd / candidate
        return _is_within(candidate, self.cwd)

    def _is_playbook_read(self, args: dict[str, Any]) -> bool:
        raw = str(args.get("path") or "").strip()
        if not raw:
            return False
        if _SKILL_REL_RE.match(raw):
            return True
        cand = Path(raw).expanduser()
        if not cand.is_absolute():
            cand = self.cwd / cand
        return _is_within(cand, _SKILLS_DIR)
