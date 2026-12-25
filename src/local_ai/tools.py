"""Local device, structured JSON web research, undoable edit, and memory tools for Baymax."""

from __future__ import annotations

import ast
import asyncio
import difflib
import fnmatch
import inspect
import json
import os
import platform
import re
import shlex
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable

from .aci import check_command_sanity
from .discipline import audit_diff_budget
from .engine import EnginePaths, _download_with_rich_progress
from .grounding import augment_command_result, collect_structured_system_info
from .harness import build_sandboxed_argv, run_system_workload
from .jobs import JobManager, stream_subprocess
from .internet import (
    _env_auth_headers_for_url,
    fetch_url,
    hf_inspect_repo,
    http_api_request,
    probe_remote_size,
    shorten_redirect_url,
    verify_file_sha256,
    web_research,
    web_search_structured,
)
from .memory import BaymaxMemoryStore

MAX_OUTPUT_CHARS = 14_000
MAX_READ_LINES = 300
DEFAULT_READ_LINES = 160
DEFAULT_READ_CHARS = 6_500
SKIP_DIRS = frozenset({".git", ".venv", "venv", "node_modules", "__pycache__", ".pytest_cache", ".run"})
_BINARY_SUFFIXES = frozenset(
    {
        ".gguf",
        ".safetensors",
        ".bin",
        ".pt",
        ".pth",
        ".onnx",
        ".so",
        ".a",
        ".o",
        ".pyc",
        ".pyo",
        ".png",
        ".jpg",
        ".jpeg",
        ".webp",
        ".gif",
        ".pdf",
        ".zip",
        ".tar",
        ".gz",
        ".xz",
        ".7z",
        ".woff",
        ".woff2",
    }
)


@dataclass
class ToolResult:
    """Structured outcome returned to both UI and model."""

    ok: bool
    summary: str
    output: str


@dataclass(frozen=True)
class _FileSnapshot:
    path: Path
    existed: bool
    content: bytes
    action: str


@dataclass
class FileUndoStack:
    """Bounded per-session file snapshot stack backing `/undo`."""

    max_entries: int = 40
    entries: list[_FileSnapshot] = field(default_factory=list)

    def record(self, path: Path, action: str) -> None:
        resolved = path.resolve()
        existed = resolved.is_file()
        data = b""
        if existed:
            try:
                data = resolved.read_bytes()
            except OSError:
                return
        self.entries.append(_FileSnapshot(path=resolved, existed=existed, content=data, action=action))
        if len(self.entries) > self.max_entries:
            del self.entries[:-self.max_entries]

    def clear(self) -> None:
        self.entries.clear()

    def undo(self, steps: int = 1) -> list[str]:
        restored: list[str] = []
        for _ in range(max(1, steps)):
            if not self.entries:
                break
            snap = self.entries.pop()
            if snap.existed:
                snap.path.parent.mkdir(parents=True, exist_ok=True)
                snap.path.write_bytes(snap.content)
                restored.append(f"Restored `{snap.path}` ({len(snap.content)} B, before {snap.action})")
            else:
                if snap.path.exists():
                    snap.path.unlink()
                    restored.append(f"Removed newly created `{snap.path}` (before {snap.action})")
                else:
                    restored.append(f"Skipped `{snap.path}` (already absent)")
        return restored


TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "list_dir",
            "description": "List dir entries.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}, "max_depth": {"type": "integer"}},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read file lines.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "start_line": {"type": "integer"},
                    "end_line": {"type": "integer"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_files",
            "description": "Regex grep workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string"},
                    "path": {"type": "string"},
                    "glob": {"type": "string"},
                    "case_insensitive": {"type": "boolean"},
                    "max_matches": {"type": "integer"},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_symbol",
            "description": "Replace one symbol atomically.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "symbol": {"type": "string"},
                    "new_body": {"type": "string"},
                },
                "required": ["path", "symbol", "new_body"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write file.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Replace text in read file (set replace_all for all matches).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "target": {"type": "string"},
                    "replacement": {"type": "string"},
                    "replace_all": {"type": "boolean"},
                },
                "required": ["path", "target", "replacement"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "multi_edit",
            "description": "Atomic multi-replace in read file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "edits": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {"target": {"type": "string"}, "replacement": {"type": "string"}},
                            "required": ["target", "replacement"],
                        },
                    },
                },
                "required": ["path", "edits"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_command",
            "description": "Run bash in cwd.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string"},
                    "timeout_s": {"type": "integer"},
                    "background": {"type": "boolean"},
                    "title": {"type": "string"},
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "job_status",
            "description": "List, tail, or cancel background jobs.",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["list", "tail", "cancel"]},
                    "job_id": {"type": "string"},
                    "lines": {"type": "integer"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "system_info",
            "description": "OS, CPU, disk, and RAM stats.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Live web search (2-6 keywords).",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "max_results": {"type": "integer"},
                    "category": {"type": "string", "enum": ["auto", "models", "code", "news", "docs", "general"]},
                    "domains": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fetch_url",
            "description": "Fetch URL/ref (pass `query` for focused passages).",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string"},
                    "query": {"type": "string"},
                    "max_chars": {"type": "integer"},
                },
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_research",
            "description": "Search+fetch+BM25 extract top sources (auto-skips 403s).",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "max_sources": {"type": "integer"},
                    "category": {"type": "string", "enum": ["auto", "models", "code", "news", "docs", "general"]},
                    "domains": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "remember_fact",
            "description": "Save user preference or fact.",
            "parameters": {
                "type": "object",
                "properties": {"key": {"type": "string"}, "value": {"type": "string"}, "category": {"type": "string"}},
                "required": ["key", "value"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "recall_memory",
            "description": "Search saved facts and lessons.",
            "parameters": {"type": "object", "properties": {"query": {"type": "string"}}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "save_lesson",
            "description": "Save reusable troubleshooting lesson.",
            "parameters": {
                "type": "object",
                "properties": {"title": {"type": "string"}, "takeaway": {"type": "string"}},
                "required": ["title", "takeaway"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "kb_search",
            "description": "Search local KB or cached raw ref_id.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "limit": {"type": "integer"},
                    "ref_id": {"type": "string"},
                    "source_kind": {"type": "string", "enum": ["all", "workspace", "episodic", "docs", "web"]},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "retrieve_raw",
            "description": "Read raw cached tool output (Headroom CCR).",
            "parameters": {
                "type": "object",
                "properties": {
                    "ref_id": {"type": "string"},
                    "query": {"type": "string"},
                    "start_line": {"type": "integer"},
                    "end_line": {"type": "integer"},
                },
                "required": ["ref_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "kb_index",
            "description": "Incrementally index path into local KB.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}, "source_kind": {"type": "string"}},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "repo_map",
            "description": "Compact AST symbol map across workspace.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}, "query": {"type": "string"}, "max_files": {"type": "integer"}},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_checks",
            "description": "Run tests/lint/build.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}, "command": {"type": "string"}, "timeout_s": {"type": "integer"}},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "hf_hub",
            "description": "Inspect HF repo GGUFs/SHA256 (`inspect`) or resume download (`download`).",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["inspect", "download"]},
                    "repo_id": {"type": "string"},
                    "filename": {"type": "string"},
                    "revision": {"type": "string"},
                    "pattern": {"type": "string"},
                    "dest_dir": {"type": "string"},
                },
                "required": ["repo_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "http_download",
            "description": "Resumable HTTP download with SHA256 check.",
            "parameters": {
                "type": "object",
                "properties": {"url": {"type": "string"}, "dest": {"type": "string"}, "sha256": {"type": "string"}},
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "http_api",
            "description": "Direct REST/JSON API call with host-scoped env tokens.",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string"},
                    "method": {"type": "string", "enum": ["GET", "HEAD", "POST", "PUT", "PATCH", "DELETE"]},
                    "params": {"type": "object"},
                    "json_body": {},
                    "headers": {"type": "object"},
                    "use_env_auth": {"type": "boolean"},
                },
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "workload_run",
            "description": "Run server/workload, probe readiness/commands, auto-kill PGID.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string"},
                    "ready_url": {"type": "string"},
                    "probe_commands": {"type": "array", "items": {"type": "string"}},
                    "startup_timeout_s": {"type": "number"},
                    "run_timeout_s": {"type": "number"},
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "git_info",
            "description": "Git status/diff/log or save/restore checkpoints.",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["status", "diff", "log", "checkpoint", "restore"]},
                    "ref": {"type": "string"},
                    "message": {"type": "string"},
                    "path": {"type": "string"},
                },
                "required": ["action"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "system_logs",
            "description": "Read-only Linux diagnostics: overview, journal, services, ports, thermal.",
            "parameters": {
                "type": "object",
                "properties": {
                    "scope": {"type": "string", "enum": ["overview", "journal", "services", "ports", "thermal"]},
                    "service": {"type": "string"},
                    "lines": {"type": "integer"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "load_tools",
            "description": "Unlock groups: git|edit|system|download|memory|all.",
            "parameters": {
                "type": "object",
                "properties": {
                    "groups": {
                        "type": "array",
                        "items": {"type": "string", "enum": ["git", "edit", "system", "download", "memory", "all"]},
                    }
                },
                "required": ["groups"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_symbol",
            "description": "AST extract one fn/class/struct by name.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "symbol": {"type": "string"},
                },
                "required": ["path", "symbol"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "find_references",
            "description": "Find defs/imports/refs of symbol.",
            "parameters": {
                "type": "object",
                "properties": {
                    "symbol": {"type": "string"},
                    "path": {"type": "string"},
                },
                "required": ["symbol"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "spawn_worker",
            "description": "Run isolated subtask worker; returns summary.",
            "parameters": {
                "type": "object",
                "properties": {
                    "task": {"type": "string"},
                    "role": {"type": "string"},
                    "mode": {"type": "string", "enum": ["read_only", "edit"]},
                    "max_steps": {"type": "integer"},
                },
                "required": ["task"],
            },
        },
    },
]

CORE_TOOL_NAMES: frozenset[str] = frozenset(
    {
        "list_dir",
        "read_file",
        "read_symbol",
        "find_references",
        "search_files",
        "write_file",
        "edit_file",
        "multi_edit",
        "run_command",
        "run_checks",
        "spawn_worker",
        "web_search",
        "fetch_url",
        "web_research",
        "kb_search",
        "load_tools",
    }
)

TOOL_GROUPS: dict[str, frozenset[str]] = {
    "git": frozenset({"git_info"}),
    "edit": frozenset({"edit_symbol"}),
    "system": frozenset({"system_info", "system_logs", "job_status", "workload_run"}),
    "download": frozenset({"hf_hub", "http_download", "http_api"}),
    "memory": frozenset({"kb_index", "retrieve_raw", "repo_map", "remember_fact", "recall_memory", "save_lesson"}),
}


def get_tool_schemas(extra_groups: set[str] | list[str] | tuple[str, ...] | None = None) -> list[dict[str, Any]]:
    """Return compact core tool schemas plus any explicitly unlocked specialty groups."""
    allowed = set(CORE_TOOL_NAMES)
    if extra_groups:
        for grp in extra_groups:
            g = str(grp or "").strip().lower()
            if g == "all":
                for names in TOOL_GROUPS.values():
                    allowed.update(names)
            elif g in TOOL_GROUPS:
                allowed.update(TOOL_GROUPS[g])
    return [t for t in TOOL_SCHEMAS if str((t.get("function") or {}).get("name") or "") in allowed]


def _resolve_path(raw: str | None, cwd: Path) -> Path:
    if not raw:
        return cwd.resolve()
    p = Path(raw).expanduser()
    return p.resolve() if p.is_absolute() else (cwd / p).resolve()


def _truncate(text: str, limit: int = MAX_OUTPUT_CHARS) -> str:
    if len(text) <= limit:
        return text
    kept = text[:limit]
    return f"{kept}\n\n... [truncated {len(text) - limit} chars]"


def _unified_diff(old: str, new: str, label: str) -> str:
    lines = list(
        difflib.unified_diff(
            old.splitlines(),
            new.splitlines(),
            fromfile=f"a/{label}",
            tofile=f"b/{label}",
            lineterm="",
        )
    )
    if not lines:
        return "(no content change)"
    return _truncate("\n".join(lines), 4000)


def _match_line_numbers(content: str, needle: str, *, limit: int = 8) -> list[int]:
    lines: list[int] = []
    pos = 0
    while len(lines) < limit:
        idx = content.find(needle, pos)
        if idx == -1:
            break
        lines.append(content.count("\n", 0, idx) + 1)
        pos = idx + max(1, len(needle))
    return lines


def _closest_file_excerpt(content: str, needle: str, *, radius: int = 4) -> str:
    file_lines = content.splitlines()
    if not file_lines:
        return ""
    first_line = next((ln.strip() for ln in needle.splitlines() if ln.strip()), "")
    if not first_line:
        return ""
    best_idx = -1
    best_score = 0.0
    for idx, fl in enumerate(file_lines):
        fs = fl.strip()
        if not fs:
            continue
        if first_line in fs or fs in first_line:
            best_idx = idx
            best_score = 1.0
            break
        score = difflib.SequenceMatcher(None, first_line, fs).ratio()
        if score > best_score:
            best_score = score
            best_idx = idx
    if best_idx < 0 or best_score < 0.55:
        return ""
    lo = max(0, best_idx - radius)
    hi = min(len(file_lines), best_idx + radius + 1)
    excerpt = "\n".join(f"  {i + 1}: {file_lines[i][:160]}" for i in range(lo, hi))
    return f"\nClosest lines in file:\n{excerpt}"


def _try_normalized_replace(
    content: str,
    old: str,
    new: str,
    *,
    replace_all: bool = False,
) -> tuple[str | None, int]:
    """Match CRLF/LF and trailing-whitespace-normalized lines when exact match fails."""
    c_lines = content.replace("\r\n", "\n").split("\n")
    o_lines = [ln.rstrip() for ln in old.replace("\r\n", "\n").split("\n")]
    if not o_lines or not any(o_lines):
        return None, 0
    c_norm = [ln.rstrip() for ln in c_lines]
    m = len(o_lines)
    match_starts: list[int] = []
    i = 0
    while i <= len(c_norm) - m:
        if c_norm[i : i + m] == o_lines:
            match_starts.append(i)
            i += m
        else:
            i += 1
    count = len(match_starts)
    if count == 0:
        return None, 0
    if count > 1 and not replace_all:
        return None, count
    n_lines = new.replace("\r\n", "\n").split("\n")
    out: list[str] = []
    prev = 0
    for st in match_starts:
        out.extend(c_lines[prev:st])
        out.extend(n_lines)
        prev = st + m
    out.extend(c_lines[prev:])
    return "\n".join(out), count


def _apply_edit_list(content: str, edits: Any, label: str) -> tuple[str | None, str | None]:
    if not isinstance(edits, list) or not edits:
        return None, "Error: `edits` must be a non-empty list of {target, replacement}."
    updated = content
    for idx, item in enumerate(edits):
        if not isinstance(item, dict):
            return None, f"Error: edits[{idx}] must be an object."
        old = item.get("target")
        new = item.get("replacement")
        if not isinstance(old, str) or not old or not isinstance(new, str):
            return None, f"Error: edits[{idx}] requires string `target` (non-empty) and `replacement`."
        count = updated.count(old)
        if count == 0:
            norm_upd, norm_cnt = _try_normalized_replace(updated, old, new, replace_all=False)
            if norm_cnt == 1 and norm_upd is not None:
                updated = norm_upd
                continue
            hint = _closest_file_excerpt(updated, old)
            return None, f"Error: edits[{idx}] target not found in {label}.{hint}"
        if count > 1:
            lns = ", ".join(str(x) for x in _match_line_numbers(updated, old))
            return None, f"Error: edits[{idx}] matched {count} times in {label} at lines {lns}; provide more context."
        updated = updated.replace(old, new, 1)
    return updated, None


def preview_tool_call(name: str, args: dict[str, Any], cwd: Path) -> tuple[str, str]:
    """Return `(headline, preview_body)` for approval cards and tool logs."""
    if name == "run_command":
        cmd = str(args.get("command", ""))
        tag = " [background]" if args.get("background") else ""
        return f"Run bash command{tag} in `{cwd}`", f"$ {cmd}"

    if name == "job_status":
        act = str(args.get("action") or "list")
        jid = str(args.get("job_id") or "")
        return f"Background jobs ({act})", f"job_id: {jid or 'all'}"

    if name == "write_file":
        target = _resolve_path(args.get("path"), cwd)
        new_text = str(args.get("content", ""))
        old_text = target.read_text(encoding="utf-8", errors="replace") if target.is_file() else ""
        action = "Overwrite" if target.exists() else "Create"
        return f"{action} file `{target}`", _unified_diff(old_text, new_text, target.name)

    if name == "edit_file":
        target = _resolve_path(args.get("path"), cwd)
        old_snippet = str(args.get("target", ""))
        new_snippet = str(args.get("replacement", ""))
        replace_all = bool(args.get("replace_all"))
        if not target.is_file():
            return f"Edit missing file `{target}`", f"File not found: {target}"
        content = target.read_text(encoding="utf-8", errors="replace")
        count = content.count(old_snippet)
        if count == 0:
            norm_upd, norm_cnt = _try_normalized_replace(content, old_snippet, new_snippet, replace_all=replace_all)
            if norm_upd is not None:
                return f"Edit file `{target}`" + (f" (all {norm_cnt})" if replace_all else ""), _unified_diff(content, norm_upd, target.name)
            return f"Edit file `{target}` (match count = 0)", f"Expected match of target snippet, found 0.{_closest_file_excerpt(content, old_snippet)}"
        if count > 1 and not replace_all:
            lns = ", ".join(str(x) for x in _match_line_numbers(content, old_snippet))
            return (
                f"Edit file `{target}` (match count = {count})",
                f"Expected 1 exact match of target snippet, found {count} at lines {lns}.",
            )
        updated = content.replace(old_snippet, new_snippet) if replace_all else content.replace(old_snippet, new_snippet, 1)
        return f"Edit file `{target}`" + (f" (all {count})" if replace_all and count > 1 else ""), _unified_diff(content, updated, target.name)

    if name == "multi_edit":
        target = _resolve_path(args.get("path"), cwd)
        edits = args.get("edits")
        n_edits = len(edits) if isinstance(edits, list) else 0
        if not target.is_file():
            return f"Multi-edit missing file `{target}`", f"File not found: {target}"
        content = target.read_text(encoding="utf-8", errors="replace")
        updated, err = _apply_edit_list(content, edits, target.name)
        if err or updated is None:
            return f"Multi-edit `{target}` ({n_edits} edits)", err or "Invalid edits."
        return f"Multi-edit `{target}` ({n_edits} edits)", _unified_diff(content, updated, target.name)

    if name == "read_symbol":
        target = _resolve_path(args.get("path"), cwd)
        sym = str(args.get("symbol") or "").strip()
        return f"Read symbol `{sym}` in `{target.name}`", f"{target} :: {sym}"

    if name == "find_references":
        target = _resolve_path(args.get("path"), cwd)
        sym = str(args.get("symbol") or "").strip()
        return f"Find refs `{sym}` in `{target.name or target}`", f"symbol: {sym}\nroot: {target}"

    if name == "spawn_worker":
        role = str(args.get("role") or "worker").strip()
        mode = str(args.get("mode") or "read_only").strip()
        task = str(args.get("task") or "").strip()
        return f"Spawn worker [{role}] ({mode})", task[:400]

    if name == "read_file":
        target = _resolve_path(args.get("path"), cwd)
        s = args.get("start_line")
        e = args.get("end_line")
        span = f" (lines {s or 1}..{e or 'end'})" if (s or e) else ""
        return f"Read `{target}`{span}", ""

    if name == "list_dir":
        target = _resolve_path(args.get("path"), cwd)
        return f"List `{target}` (depth {args.get('max_depth', 1)})", ""

    if name == "search_files":
        target = _resolve_path(args.get("path"), cwd)
        g = f" [{args['glob']}]" if args.get("glob") else ""
        return f"Search `{args.get('pattern', '')}`{g} in `{target}`", ""

    if name == "system_info":
        return "Inspect local system info", ""

    if name == "git_info":
        act = str(args.get("action") or "status")
        ref = str(args.get("ref") or "")
        return f"Git {act}" + (f" ({ref})" if ref else ""), str(args.get("message") or "")

    if name == "system_logs":
        scope = str(args.get("scope") or "overview")
        svc = str(args.get("service") or "")
        return f"Linux diagnostics ({scope}" + (f": {svc}" if svc else "") + ")", ""

    if name == "load_tools":
        groups = args.get("groups") or []
        return f"Unlock tool group(s): {', '.join(str(g) for g in groups)}", ""

    if name == "web_search":
        return f"Search web JSON: `{args.get('query', '')}`", ""

    if name == "fetch_url":
        return f"Fetch URL JSON `{args.get('url', '')}`", ""

    if name == "web_research":
        return f"Autonomous web research: `{args.get('query', '')}`", ""

    if name == "remember_fact":
        return f"Remember `{args.get('key', '')}`", str(args.get("value", ""))

    if name == "recall_memory":
        return f"Recall memory `{args.get('query', '') or '*'}`", ""

    if name == "save_lesson":
        return f"Save lesson `{args.get('title', '')}`", str(args.get("takeaway", ""))

    if name == "kb_search":
        return f"Search local KB `{args.get('query', '')}`", ""

    if name == "kb_index":
        target = _resolve_path(args.get("path"), cwd)
        return f"Index KB `{target}`", ""

    if name == "repo_map":
        target = _resolve_path(args.get("path"), cwd)
        q = str(args.get("query") or "").strip()
        return f"AST repo map `{target}`" + (f" ({q})" if q else ""), ""

    if name == "run_checks":
        target = _resolve_path(args.get("path"), cwd)
        cmd = str(args.get("command") or "").strip()
        return f"Run checks in `{target}`" + (f" (`{cmd}`)" if cmd else " (auto-detect)"), ""

    if name == "hf_hub":
        action = str(args.get("action") or "inspect").strip().lower()
        repo = str(args.get("repo_id") or "").strip()
        fn = str(args.get("filename") or "").strip()
        pat = str(args.get("pattern") or "").strip()
        if action == "download":
            return f"HF download `{repo}/{fn}`", str(args.get("dest_dir") or "models/...")
        return f"HF inspect `{repo}`" + (f" [{pat}]" if pat else ""), ""

    if name == "http_download":
        url = str(args.get("url") or "").strip()
        dest = str(args.get("dest") or "(auto filename in cwd)")
        return f"HTTP download `{url}`", f"-> {dest}"

    if name == "http_api":
        meth = str(args.get("method") or "GET").strip().upper()
        url = str(args.get("url") or "").strip()
        body_preview = ""
        if args.get("json_body") is not None:
            body_preview = json.dumps(args["json_body"], ensure_ascii=False)[:240]
        return f"HTTP {meth} `{url}`", body_preview

    if name == "workload_run":
        cmd = str(args.get("command") or "").strip()
        rurl = str(args.get("ready_url") or "").strip()
        return f"Run workload `{cmd}`", (f"probe {rurl}" if rurl else "")

    return f"Tool `{name}`", str(args)


def _exec_list_dir(args: dict[str, Any], cwd: Path) -> ToolResult:
    root = _resolve_path(args.get("path"), cwd)
    if not root.exists():
        return ToolResult(False, f"Missing path: {root}", f"Error: {root} does not exist.")
    if not root.is_dir():
        return ToolResult(False, f"Not a directory: {root}", f"Error: {root} is not a directory.")
    depth_limit = max(1, min(4, int(args.get("max_depth") or 1)))
    entries: list[str] = []

    def walk(cur: Path, depth: int) -> None:
        if len(entries) >= 300:
            return
        try:
            children = sorted(cur.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
        except OSError as exc:
            entries.append(f"  [unreadable: {exc}]")
            return
        for child in children:
            if child.name in SKIP_DIRS:
                continue
            rel = child.relative_to(root)
            suffix = "/" if child.is_dir() else f" ({child.stat().st_size} B)"
            entries.append(f"{rel}{suffix}")
            if len(entries) >= 300:
                entries.append("... [listing capped at 300 entries]")
                return
            if child.is_dir() and depth < depth_limit:
                walk(child, depth + 1)

    walk(root, 1)
    body = "\n".join(entries) if entries else "(empty directory)"
    return ToolResult(True, f"{len(entries)} entries in {root}", _truncate(body))


def _record_file_state(path: Path, file_state: dict[Path, tuple[int, int]] | None) -> None:
    if file_state is None:
        return
    try:
        st = path.resolve().stat()
        file_state[path.resolve()] = (int(st.st_mtime_ns), int(st.st_size))
    except OSError:
        pass


def _check_read_before_edit(path: Path, file_state: dict[Path, tuple[int, int]] | None) -> str | None:
    """Enforce read-before-edit & stale-mtime protection when a session `file_state` tracker is active."""
    if file_state is None:
        return None
    resolved = path.resolve()
    if resolved not in file_state:
        return (
            f"Error: `{path}` has not been read yet in this session. "
            f"Call `read_file` on `{path}` first before editing."
        )
    try:
        st = resolved.stat()
    except OSError:
        return None
    prev_mtime, prev_size = file_state[resolved]
    if int(st.st_mtime_ns) != prev_mtime or int(st.st_size) != prev_size:
        return (
            f"Error: `{path}` changed on disk since last read (`read_file`). "
            f"Re-read `{path}` first so your edit targets current lines."
        )
    return None


def _fast_python_ast_lint(path: Path, content: str) -> str:
    """Sub-millisecond Python AST syntax + local-import sanity check."""
    try:
        tree = ast.parse(content, filename=str(path))
    except SyntaxError as exc:
        return f"lint WARNING {path.name}:{exc.lineno or 1}: {exc.msg}"

    # Check relative imports and local package imports against sibling modules.
    missing: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.level > 0:
            base = path.parent
            for _ in range(node.level - 1):
                base = base.parent
            if node.module:
                mod_rel = Path(*node.module.split("."))
                cand_py = base / f"{mod_rel}.py"
                cand_pkg = base / mod_rel / "__init__.py"
                if not cand_py.is_file() and not cand_pkg.is_file():
                    missing.append(f"L{node.lineno}:.{node.module}")
    if missing:
        return f"syntax: ok | import WARNING {path.name}: unresolved relative {', '.join(missing[:3])}"
    return "syntax: ok"


def _post_edit_syntax_note(path: Path, content: str, *, memory: BaymaxMemoryStore | None = None) -> str:
    """Immediate <2ms PostToolUse syntax/lint + auto-KB refresh hook on edits."""
    notes: list[str] = []
    if memory is not None:
        try:
            if memory.kb.index_file(path):
                notes.append("kb: synced")
        except Exception:
            pass
    ext = path.suffix.lower()
    if ext == ".py":
        notes.insert(0, _fast_python_ast_lint(path, content))
    elif ext == ".json":
        try:
            json.loads(content)
            notes.insert(0, "json: ok")
        except json.JSONDecodeError as exc:
            notes.insert(0, f"json WARNING {path.name}:{exc.lineno}: {exc.msg}")
    elif ext in (".kt", ".kts", ".xml", ".properties"):
        try:
            from .orchestrator import fast_static_file_lint

            warns = fast_static_file_lint(path, content)
            if warns:
                notes.insert(0, "lint WARNING " + " | ".join(warns[:3]))
            else:
                notes.insert(0, "lint: ok")
        except Exception:
            pass
    return ("\n[" + " | ".join(notes) + "]") if notes else ""


def _exec_read_file(
    args: dict[str, Any],
    cwd: Path,
    *,
    file_state: dict[Path, tuple[int, int]] | None = None,
) -> ToolResult:
    target = _resolve_path(args.get("path"), cwd)
    raw_path = str(args.get("path") or "").strip()
    if not target.is_file() and re.match(r"^skills/[a-z0-9_-]+\.md$", raw_path, re.IGNORECASE):
        repo_skill = (Path(__file__).resolve().parents[2] / raw_path).resolve()
        skills_root = (Path(__file__).resolve().parents[2] / "skills").resolve()
        if repo_skill.is_file() and repo_skill.parent == skills_root:
            target = repo_skill
    if not target.is_file():
        return ToolResult(False, f"Not found: {target}", f"Error: file not found: {target}")
    try:
        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError as exc:
        return ToolResult(False, f"Read failed: {exc}", f"Error reading {target}: {exc}")
    _record_file_state(target, file_state)

    start = max(1, int(args.get("start_line") or 1))
    end_req = args.get("end_line")
    if end_req is None:
        line_cap = DEFAULT_READ_LINES
        char_cap = DEFAULT_READ_CHARS
        end = min(len(lines), start + line_cap - 1)
    else:
        line_cap = MAX_READ_LINES
        char_cap = MAX_OUTPUT_CHARS
        end = min(len(lines), int(end_req))
        if end - start + 1 > line_cap:
            end = start + line_cap - 1
    chunk = [f"{i}: {lines[i - 1]}" for i in range(start, end + 1) if 1 <= i <= len(lines)]
    note = (
        f"\n... [{len(lines) - end} more lines — pass start_line/end_line to read more]"
        if end < len(lines)
        else ""
    )
    body = "\n".join(chunk) + note
    return ToolResult(True, f"Read {len(chunk)} lines from {target.name}", _truncate(body, limit=char_cap))


def _iter_text_files(root: Path, *, glob_pattern: str = "") -> list[Path]:
    out: list[Path] = []
    stack: list[Path] = [root]
    while stack:
        cur = stack.pop()
        try:
            with os.scandir(cur) as it:
                entries = sorted(it, key=lambda e: e.name)
        except OSError:
            continue
        subdirs: list[Path] = []
        for entry in entries:
            if entry.name in SKIP_DIRS:
                continue
            try:
                if entry.is_dir(follow_symlinks=False):
                    subdirs.append(Path(entry.path))
                    continue
                if not entry.is_file(follow_symlinks=False):
                    continue
                p = Path(entry.path)
                if p.suffix.lower() in _BINARY_SUFFIXES:
                    continue
                if glob_pattern:
                    rel = str(p.relative_to(root))
                    if not (fnmatch.fnmatch(entry.name, glob_pattern) or fnmatch.fnmatch(rel, glob_pattern)):
                        continue
                if entry.stat(follow_symlinks=False).st_size <= 1_500_000:
                    out.append(p)
                    if len(out) >= 5000:
                        return out
            except OSError:
                continue
        stack.extend(reversed(subdirs))
    return out


def _exec_search_files(args: dict[str, Any], cwd: Path) -> ToolResult:
    pattern = str(args.get("pattern", ""))
    if not pattern:
        return ToolResult(False, "Empty search pattern", "Error: pattern cannot be empty.")
    root = _resolve_path(args.get("path"), cwd)
    if not root.exists():
        return ToolResult(False, f"Missing path: {root}", f"Error: path not found: {root}")
    flags = re.IGNORECASE if args.get("case_insensitive") else 0
    try:
        regex = re.compile(pattern, flags)
    except re.error as exc:
        return ToolResult(False, f"Invalid regex: {exc}", f"Error compiling regex: {exc}")

    glob_pat = str(args.get("glob") or "").strip()
    max_matches = max(1, min(300, int(args.get("max_matches") or 120)))
    matches: list[str] = []
    files = [root] if root.is_file() else _iter_text_files(root, glob_pattern=glob_pat)
    for file_path in files:
        try:
            raw = file_path.read_bytes()
        except OSError:
            continue
        if b"\x00" in raw[:512]:
            continue
        text = raw.decode("utf-8", errors="replace")
        rel = file_path.name if root.is_file() else str(file_path.relative_to(root))
        for lineno, line in enumerate(text.splitlines(), 1):
            if regex.search(line):
                matches.append(f"{rel}:{lineno}: {line[:220]}")
                if len(matches) >= max_matches:
                    matches.append(f"... [search capped at {max_matches} matches]")
                    return ToolResult(True, f"{max_matches}+ matches", _truncate("\n".join(matches)))
    if not matches:
        return ToolResult(True, "0 matches", "No matches found.")
    return ToolResult(True, f"{len(matches)} matches", _truncate("\n".join(matches)))


def _check_brace_balance(text: str) -> str | None:
    stack: list[str] = []
    pairs = {"{": "}", "(": ")", "[": "]"}
    closers = {"}": "{", ")": "(", "]": "["}
    in_str: str | None = None
    in_line_comment = False
    in_block_comment = False
    esc = False
    n = len(text)
    i = 0
    while i < n:
        ch = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        if in_line_comment:
            if ch == "\n":
                in_line_comment = False
            i += 1
            continue
        if in_block_comment:
            if ch == "*" and nxt == "/":
                in_block_comment = False
                i += 2
                continue
            i += 1
            continue
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == in_str:
                in_str = None
            elif in_str != "`" and ch == "\n":
                return f"unclosed string {in_str!r}"
            i += 1
            continue
        if ch == "/" and nxt == "/":
            in_line_comment = True
            i += 2
            continue
        if ch == "/" and nxt == "*":
            in_block_comment = True
            i += 2
            continue
        if ch == "'":
            # Rust lifetimes like 'a / 'static are not char literals unless closed within 1-2 chars (e.g. 'x', '\n').
            if i + 2 < n and text[i + 2] == "'":
                i += 3
                continue
            if nxt == "\\" and i + 3 < n and text[i + 3] == "'":
                i += 4
                continue
            if nxt and (nxt.isalpha() or nxt == "_"):
                i += 1
                continue
            in_str = ch
            i += 1
            continue
        if ch in ('"', "`"):
            in_str = ch
            i += 1
            continue
        if ch in pairs:
            stack.append(ch)
        elif ch in closers:
            if not stack or stack[-1] != closers[ch]:
                return f"unmatched {ch!r}"
            stack.pop()
        i += 1
    if in_block_comment:
        return "unclosed block comment '/*'"
    if in_str:
        return f"unclosed string {in_str!r}"
    if stack:
        return f"unclosed {stack[-1]!r}"
    return None


def _exec_edit_symbol(
    args: dict[str, Any],
    cwd: Path,
    *,
    undo_stack: FileUndoStack | None = None,
    file_state: dict[Path, tuple[int, int]] | None = None,
    memory: BaymaxMemoryStore | None = None,
) -> ToolResult:
    from .intelligence import extract_symbol_source

    target = _resolve_path(args.get("path"), cwd)
    symbol = str(args.get("symbol") or "").strip()
    new_body = str(args.get("new_body") or "")
    if not symbol or not new_body.strip():
        return ToolResult(False, "Missing symbol or new_body", "Error: symbol and new_body are required.")
    if not target.is_file():
        return ToolResult(False, f"Missing file: {target}", f"Error: file not found: {target}")
    if guard := _check_read_before_edit(target, file_state):
        return ToolResult(False, "Read before edit required", guard)
    info = extract_symbol_source(target, symbol)
    if not info.get("found"):
        return ToolResult(False, f"Symbol not found: {symbol}", f"Error: symbol {symbol!r} not found in {target}.")

    try:
        old_text = target.read_text(encoding="utf-8")
    except OSError as exc:
        return ToolResult(False, f"Read failed: {exc}", f"Error reading {target}: {exc}")
    lines = old_text.splitlines(keepends=True)
    s_ln = max(1, int(info["start_line"]))
    e_ln = min(len(lines), int(info["end_line"]))
    orig_first = next((ln for ln in lines[s_ln - 1 : e_ln] if ln.strip()), lines[s_ln - 1])
    orig_indent = orig_first[: len(orig_first) - len(orig_first.lstrip(" \t"))]
    body_lines = new_body.splitlines(keepends=True)
    new_first = next((ln for ln in body_lines if ln.strip()), "")
    new_indent = new_first[: len(new_first) - len(new_first.lstrip(" \t"))]
    if orig_indent and not new_indent and target.suffix.lower() == ".py":
        replacement = "".join((orig_indent + ln if ln.strip() else ln) for ln in body_lines)
    else:
        replacement = new_body
    if not replacement.endswith("\n"):
        replacement += "\n"
    updated = "".join(lines[: s_ln - 1]) + replacement + "".join(lines[e_ln:])

    ext = target.suffix.lower()
    if ext == ".py":
        try:
            ast.parse(updated, filename=str(target))
        except SyntaxError as exc:
            return ToolResult(
                False,
                "Syntax check rejected edit",
                f"Error: edit_symbol aborted before disk write — Python SyntaxError line {exc.lineno}: {exc.msg}",
            )
    elif ext in (".c", ".h", ".cpp", ".hpp", ".cc", ".js", ".jsx", ".ts", ".tsx", ".go", ".rs"):
        if bad := _check_brace_balance(replacement):
            return ToolResult(
                False,
                "Brace check rejected edit",
                f"Error: edit_symbol aborted before disk write — {bad} in new_body.",
            )

    if undo_stack is not None:
        undo_stack.record(target, f"edit_symbol:{symbol}")
    try:
        target.write_text(updated, encoding="utf-8")
    except OSError as exc:
        return ToolResult(False, f"Write failed: {exc}", f"Error writing {target}: {exc}")
    _record_file_state(target, file_state)
    syn = _post_edit_syntax_note(target, updated, memory=memory)
    budget = audit_diff_budget(target, old_text, updated, kb=memory.kb if memory else None)
    return ToolResult(
        True,
        f"Edited {symbol} in {target.name}",
        _unified_diff(old_text, updated, target.name) + syn + "\n" + budget.format_note(),
    )


def _exec_write_file(
    args: dict[str, Any],
    cwd: Path,
    *,
    undo_stack: FileUndoStack | None = None,
    file_state: dict[Path, tuple[int, int]] | None = None,
    memory: BaymaxMemoryStore | None = None,
) -> ToolResult:
    target = _resolve_path(args.get("path"), cwd)
    raw_content = args.get("content", "")
    content = "" if raw_content is None else str(raw_content)
    old_text = ""
    if target.is_file():
        try:
            old_text = target.read_text(encoding="utf-8", errors="replace")
        except OSError:
            old_text = ""
    if undo_stack is not None:
        undo_stack.record(target, "write_file")
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    except OSError as exc:
        return ToolResult(False, f"Write failed: {exc}", f"Error writing {target}: {exc}")
    _record_file_state(target, file_state)
    syn = _post_edit_syntax_note(target, content, memory=memory)
    budget_note = ""
    if target.suffix.lower() in (".py", ".c", ".h", ".cpp", ".hpp", ".cc", ".js", ".jsx", ".ts", ".tsx", ".go", ".rs"):
        budget_note = "\n" + audit_diff_budget(target, old_text, content, kb=memory.kb if memory else None).format_note()
    return ToolResult(True, f"Wrote {len(content)} bytes to {target}", f"Saved {target} ({len(content)} chars).{syn}{budget_note}")


def _exec_edit_file(
    args: dict[str, Any],
    cwd: Path,
    *,
    undo_stack: FileUndoStack | None = None,
    file_state: dict[Path, tuple[int, int]] | None = None,
    memory: BaymaxMemoryStore | None = None,
) -> ToolResult:
    target = _resolve_path(args.get("path"), cwd)
    old = "" if args.get("target") is None else str(args.get("target", ""))
    if not old:
        return ToolResult(False, "Empty target", "Error: target text must be non-empty.")
    new = str(args.get("replacement", ""))
    replace_all = bool(args.get("replace_all"))
    if not target.is_file():
        return ToolResult(False, f"Missing file: {target}", f"Error: file not found: {target}")
    if guard := _check_read_before_edit(target, file_state):
        return ToolResult(False, "Read before edit required", guard)
    try:
        content = target.read_text(encoding="utf-8")
    except OSError as exc:
        return ToolResult(False, f"Read failed: {exc}", f"Error reading {target}: {exc}")
    count = content.count(old)
    updated: str | None = None
    if count == 0:
        norm_upd, norm_cnt = _try_normalized_replace(content, old, new, replace_all=replace_all)
        if norm_upd is not None:
            updated = norm_upd
            count = norm_cnt
        else:
            hint = _closest_file_excerpt(content, old)
            return ToolResult(False, "Target snippet not found", f"Error: exact target text not found in {target}.{hint}")
    elif count > 1 and not replace_all:
        lns = ", ".join(str(x) for x in _match_line_numbers(content, old))
        return ToolResult(
            False,
            f"Ambiguous ({count} matches)",
            f"Error: found {count} matches in {target} at lines {lns}; provide more surrounding context, "
            f"pass replace_all=true to replace all {count} matches, or use write_file.",
        )
    else:
        updated = content.replace(old, new) if replace_all else content.replace(old, new, 1)
    if undo_stack is not None:
        undo_stack.record(target, "edit_file")
    try:
        target.write_text(updated, encoding="utf-8")
    except OSError as exc:
        return ToolResult(False, f"Write failed: {exc}", f"Error writing {target}: {exc}")
    _record_file_state(target, file_state)
    syn = _post_edit_syntax_note(target, updated, memory=memory)
    budget_note = ""
    if target.suffix.lower() in (".py", ".c", ".h", ".cpp", ".hpp", ".cc", ".js", ".jsx", ".ts", ".tsx", ".go", ".rs"):
        budget_note = "\n" + audit_diff_budget(target, content, updated, kb=memory.kb if memory else None).format_note()
    return ToolResult(True, f"Edited {target.name}", _unified_diff(content, updated, target.name) + syn + budget_note)


def _exec_multi_edit(
    args: dict[str, Any],
    cwd: Path,
    *,
    undo_stack: FileUndoStack | None = None,
    file_state: dict[Path, tuple[int, int]] | None = None,
    memory: BaymaxMemoryStore | None = None,
) -> ToolResult:
    target = _resolve_path(args.get("path"), cwd)
    edits = args.get("edits")
    if not target.is_file():
        return ToolResult(False, f"Missing file: {target}", f"Error: file not found: {target}")
    if guard := _check_read_before_edit(target, file_state):
        return ToolResult(False, "Read before edit required", guard)
    try:
        content = target.read_text(encoding="utf-8")
    except OSError as exc:
        return ToolResult(False, f"Read failed: {exc}", f"Error reading {target}: {exc}")
    updated, err = _apply_edit_list(content, edits, target.name)
    if err or updated is None:
        return ToolResult(False, "Multi-edit failed", err or "Error validating edits.")
    if undo_stack is not None:
        undo_stack.record(target, "multi_edit")
    try:
        target.write_text(updated, encoding="utf-8")
    except OSError as exc:
        return ToolResult(False, f"Write failed: {exc}", f"Error writing {target}: {exc}")
    _record_file_state(target, file_state)
    count = len(edits) if isinstance(edits, list) else 0
    syn = _post_edit_syntax_note(target, updated, memory=memory)
    return ToolResult(True, f"Multi-edited {target.name} ({count} edits)", _unified_diff(content, updated, target.name) + syn)


_LONG_CMD_RE = re.compile(
    r"\b(flatpak|dnf|apt|apt-get|pip|uv\s+pip|cargo|npm|yarn|pnpm|git\s+clone|docker|curl|wget|make)\b",
    re.IGNORECASE,
)
_VERSION_FLAGS = frozenset({"--version", "-v", "-V"})
_FLATPAK_APP_ID_RE = re.compile(r"^[A-Za-z0-9_.-]+\.[A-Za-z0-9_.-]+\.[A-Za-z0-9_.-]+$")
_GUI_NO_VERSION_BINS = frozenset(
    {"telegram-desktop", "obsidian", "spotify", "discord", "slack", "signal-desktop"}
)
_REDIR_TOK_RE = re.compile(r"^(?:\d*>&\d+|\d*>>?.*|</dev/null)$")


def _inspect_gui_version_segment(seg: str) -> tuple[str | None, str | None]:
    """Return `(safe_cmd, note)` to rewrite, `(None, error)` to block, or `(None, None)`."""
    try:
        toks = shlex.split(seg)
    except ValueError:
        return None, None
    while toks and _REDIR_TOK_RE.match(toks[-1]):
        toks.pop()
    # Skip harmless wrapper prefixes (`timeout 5 ...`, `env KEY=VAL ...`).
    i = 0
    while i < len(toks):
        base = Path(toks[i]).name
        if base == "timeout" and i + 1 < len(toks):
            i += 2
            while i < len(toks) and toks[i].startswith("-"):
                i += 1
            continue
        if base == "env":
            i += 1
            while i < len(toks) and ("=" in toks[i] or toks[i].startswith("-")):
                i += 1
            continue
        break
    toks = toks[i:]
    if not toks:
        return None, None
    head = Path(toks[0]).name
    if head == "flatpak" and len(toks) >= 3 and toks[1] == "run":
        scope_flags: list[str] = []
        app_id = ""
        rest_args: list[str] = []
        has_command_opt = False
        idx = 2
        while idx < len(toks):
            t = toks[idx]
            if not app_id and t.startswith("-"):
                if t in ("--user", "--system"):
                    scope_flags.append(t)
                elif t == "--command" or t.startswith("--command="):
                    has_command_opt = True
                idx += 1
                continue
            if not app_id:
                app_id = t
                rest_args = toks[idx + 1 :]
                break
        if (
            not has_command_opt
            and _FLATPAK_APP_ID_RE.match(app_id)
            and len(rest_args) == 1
            and rest_args[0] in _VERSION_FLAGS
        ):
            safe_parts = ["flatpak", "info", *scope_flags, app_id]
            safe_cmd = shlex.join(safe_parts)
            note = (
                f"[SAFE_VERSION_CHECK: blocked `{shlex.join(toks[: idx + 2])}` because GUI Flatpak apps "
                f"open their window and hang; ran `{safe_cmd}` instead.]"
            )
            return safe_cmd, note
    if head in _GUI_NO_VERSION_BINS and len(toks) == 2 and toks[1] in _VERSION_FLAGS:
        return (
            None,
            f"Error: blocked `{head} {toks[1]}` because this GUI app can launch its window and hang "
            "instead of printing a version. Use package metadata instead (`rpm -q <pkg>`, "
            "`dnf info --installed <pkg>`, or `flatpak info <app_id>`).",
        )
    return None, None


def _guard_gui_version_probe(cmd: str) -> tuple[str | None, str | None]:
    """Rewrite or block GUI `--version` invocations so apps never pop open uninvited."""
    has_shell_ops = any(op in cmd for op in ("&&", "||", ";", "|", "\n", "$(", "`"))
    if not has_shell_ops:
        return _inspect_gui_version_segment(cmd)
    for seg in re.split(r"(?:&&|\|\||;|\||\n)", cmd):
        seg_s = seg.strip()
        if not seg_s:
            continue
        safe_cmd, msg = _inspect_gui_version_segment(seg_s)
        if safe_cmd is not None:
            return (
                None,
                f"Error: blocked GUI version probe inside compound command. "
                f"Run `{safe_cmd}` separately instead of `flatpak run ... --version`.",
            )
        if msg is not None:
            return None, msg
    return None, None


async def _exec_run_command(
    args: dict[str, Any],
    cwd: Path,
    *,
    sandbox_mode: str = "off",
    on_output: Callable[[str], None] | None = None,
    job_manager: JobManager | None = None,
    on_job_complete: Callable[[Any], None] | None = None,
) -> ToolResult:
    cmd = str(args.get("command", "")).strip()
    if not cmd:
        return ToolResult(False, "Empty command", "Error: command cannot be empty.")
    safe_cmd, guard_msg = _guard_gui_version_probe(cmd)
    if safe_cmd is None and guard_msg is not None:
        return ToolResult(False, "Blocked GUI launch version check", guard_msg)
    if safe_cmd is not None:
        cmd = safe_cmd
    preflight = check_command_sanity(cmd, allow_system_pkg=bool(args.get("allow_system_pkg")))
    if preflight is not None:
        return ToolResult(False, f"Blocked ({preflight['rule']})", preflight["message"])
    is_long = bool(_LONG_CMD_RE.search(cmd))
    default_t = 300 if is_long else 45
    timeout = max(1, min(600, int(args.get("timeout_s") or default_t)))
    idle_timeout = min(timeout, 150 if is_long else 120)
    argv, used_bwrap = build_sandboxed_argv(cmd, cwd, sandbox_mode=sandbox_mode)

    if bool(args.get("background")) and job_manager is not None:
        job = job_manager.start_shell_job(
            argv,
            command=cmd,
            cwd=cwd,
            title=str(args.get("title") or "").strip(),
            sandbox_mode=sandbox_mode,
            timeout_s=float(max(timeout, 600)),
            idle_timeout_s=180.0,
            on_complete=on_job_complete,
        )
        return ToolResult(
            True,
            f"started {job.id} (bg)",
            _compact_json(
                {
                    **job.summary_dict(),
                    "ok": True,
                    "message": "Started in background with live KDE progress popup; reply to user now and monitor with `job_status` or `/jobs`.",
                },
                limit=2000,
            ),
        )

    def _emit_line(line: str, is_err: bool) -> None:
        if on_output is not None:
            on_output(f"[stderr] {line}" if is_err else line)

    code, stdout, stderr, timeout_reason = await stream_subprocess(
        argv,
        cwd,
        timeout_s=float(timeout),
        idle_timeout_s=float(idle_timeout),
        on_line=_emit_line,
    )
    if timeout_reason:
        tail = "\n".join((stdout + "\n" + stderr).strip().splitlines()[-12:])
        msg = f"Error: command timed out ({timeout_reason})." + (f"\n[tail]\n{tail}" if tail else "")
        return ToolResult(False, f"Timed out ({timeout_reason})", msg)

    combined = ""
    if stdout:
        combined += stdout
    if stderr:
        combined += ("\n[stderr]\n" if combined else "[stderr]\n") + stderr
    combined = combined.strip() or "(no output)"
    if used_bwrap and code != 0 and any(k in combined.lower() for k in ("read-only file system", "operation not permitted", "network is unreachable")):
        combined += f"\n[sandbox ({sandbox_mode}) blocked access outside workspace; use `/sandbox off` if intentional]"
    # Truncate raw output first, then attach grounding tags so [DISPATCH_ONLY]/[VERIFY_READBACK] are never sliced off.
    raw_body = _truncate(f"exit_code: {code}\n{combined}")
    tagged_body = await asyncio.to_thread(augment_command_result, cmd, code, raw_body)
    if guard_msg:
        tagged_body = f"{tagged_body}\n{guard_msg}"
    return ToolResult(
        ok=(code == 0),
        summary=("safe version check" if guard_msg else f"exit {code}") + (f" [bwrap:{sandbox_mode}]" if used_bwrap else ""),
        output=tagged_body,
    )


async def _exec_job_status(args: dict[str, Any], job_manager: JobManager | None) -> ToolResult:
    if job_manager is None:
        return ToolResult(False, "No job manager", json.dumps({"ok": False, "error": "Background jobs unavailable."}))
    action = str(args.get("action") or "list").strip().lower()
    job_id = str(args.get("job_id") or "").strip()
    if action == "list":
        jobs = job_manager.list_jobs()
        return ToolResult(True, f"{len(jobs)} jobs ({job_manager.active_count()} running)", _compact_json({"jobs": jobs}, limit=3500))
    if action == "tail":
        lines = max(1, min(100, int(args.get("lines") or 25)))
        info = job_manager.tail_job(job_id, lines=lines)
        if info is None:
            return ToolResult(False, f"Unknown job {job_id or '(none)'}", f"Error: job {job_id!r} not found.")
        return ToolResult(True, f"{info['id']} ({info['status']})", _compact_json(info, limit=4500))
    if action == "cancel":
        cancelled = await job_manager.cancel_job(job_id)
        return ToolResult(cancelled, f"cancelled {job_id}" if cancelled else f"not running: {job_id}", json.dumps({"ok": cancelled, "job_id": job_id}))
    return ToolResult(False, f"Invalid action {action!r}", "Error: action must be list, tail, or cancel.")


async def _exec_run_checks(
    args: dict[str, Any],
    cwd: Path,
    *,
    sandbox_mode: str = "off",
    on_output: Callable[[str], None] | None = None,
) -> ToolResult:
    """Auto-detect project test/lint runners or run explicit `command`, returning structured pass/fail."""
    root = _resolve_path(args.get("path"), cwd)
    if not root.exists():
        return ToolResult(False, f"Missing path: {root}", f"Error: {root} does not exist.")
    work_dir = root if root.is_dir() else root.parent

    explicit = str(args.get("command") or "").strip()
    cmds: list[str] = [explicit] if explicit else []
    if not cmds:
        venv_pytest = work_dir / ".venv" / "bin" / "pytest"
        if venv_pytest.is_file() and (work_dir / "tests").is_dir():
            cmds.append(f'"{venv_pytest}" -q')
        elif shutil.which("pytest") and ((work_dir / "tests").is_dir() or (work_dir / "pyproject.toml").is_file()):
            cmds.append("pytest -q")
        if (work_dir / "colibri" / "c" / "tools" / "check_env_registry.py").is_file():
            py_bin = str(work_dir / ".venv" / "bin" / "python") if (work_dir / ".venv" / "bin" / "python").is_file() else "python3"
            cmds.append(f'"{py_bin}" colibri/c/tools/check_env_registry.py')
        if (work_dir / "Cargo.toml").is_file():
            cmds.append("cargo test --quiet")
        if (work_dir / "go.mod").is_file():
            cmds.append("go test ./...")
        if (work_dir / "package.json").is_file():
            try:
                pkg = json.loads((work_dir / "package.json").read_text(encoding="utf-8", errors="replace"))
                if isinstance(pkg, dict) and isinstance(pkg.get("scripts"), dict) and "test" in pkg["scripts"]:
                    cmds.append("npm test --silent")
            except ValueError:
                pass
    if not cmds:
        return ToolResult(False, "No test runner detected", "Error: no test suite detected; pass `command` explicitly.")

    timeout = max(5, min(180, int(args.get("timeout_s") or 60)))
    runs: list[dict[str, Any]] = []
    all_ok = True
    for cmd in cmds[:3]:
        res = await _exec_run_command({"command": cmd, "timeout_s": timeout}, work_dir, sandbox_mode=sandbox_mode, on_output=on_output)
        tail_lines = res.output.splitlines()[-45:]
        runs.append({"command": cmd, "ok": res.ok, "tail": "\n".join(tail_lines)})
        if not res.ok:
            all_ok = False
    summary = f"{sum(1 for r in runs if r['ok'])}/{len(runs)} checks passed"
    return ToolResult(all_ok, summary, _compact_json({"cwd": str(work_dir), "ok": all_ok, "checks": runs}, limit=6500))


def _run_bounded_cmd(argv: list[str], cwd: Path, *, timeout_s: float = 6.0) -> tuple[int, str, str]:
    """Run an argv command with `shell=False` and bounded wait."""
    try:
        proc = subprocess.run(
            argv,
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=timeout_s,
            stdin=subprocess.DEVNULL,
        )
        return int(proc.returncode), (proc.stdout or "").strip(), (proc.stderr or "").strip()
    except FileNotFoundError:
        return 127, "", f"{argv[0]}: command not found"
    except subprocess.TimeoutExpired:
        return 124, "", f"{argv[0]} timed out after {timeout_s:.0f}s"
    except OSError as exc:
        return 1, "", str(exc)


def _git_toplevel(cwd: Path) -> Path | None:
    rc, out, _ = _run_bounded_cmd(["git", "rev-parse", "--show-toplevel"], cwd)
    if rc == 0 and out:
        return Path(out).resolve()
    return None


def create_git_checkpoint(cwd: Path, label: str = "manual") -> dict[str, Any]:
    """Save a non-destructive snapshot ref under `refs/baymax-checkpoints/*`."""
    top = _git_toplevel(cwd)
    if top is None:
        return {"ok": False, "error": "Not a git repository."}
    rc_head, head_oid, err_head = _run_bounded_cmd(["git", "rev-parse", "HEAD"], top)
    if rc_head != 0 or not head_oid:
        return {"ok": False, "error": err_head or "Repository has no HEAD commit yet."}
    _, st_out, _ = _run_bounded_cmd(["git", "status", "--porcelain"], top)
    dirty = bool(st_out)
    snap_oid = head_oid
    if dirty:
        rc_stash, stash_oid, err_stash = _run_bounded_cmd(["git", "stash", "create", label or "baymax"], top)
        if rc_stash == 0 and stash_oid:
            snap_oid = stash_oid.splitlines()[0].strip()
        elif err_stash:
            return {"ok": False, "error": err_stash}
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "-", (label or "manual").strip()).strip("-")[:32] or "manual"
    stamp = time.strftime("%Y%m%d-%H%M%S")
    ref_short = f"baymax-checkpoints/{stamp}-{slug}"
    ref_full = f"refs/{ref_short}"
    rc_ref, _, err_ref = _run_bounded_cmd(["git", "update-ref", ref_full, snap_oid], top)
    if rc_ref != 0:
        return {"ok": False, "error": err_ref or "Failed to record checkpoint ref."}
    return {
        "ok": True,
        "ref": ref_short,
        "oid": snap_oid[:8],
        "dirty": dirty,
        "repo": str(top),
    }


def list_git_checkpoints(cwd: Path, *, limit: int = 12) -> dict[str, Any]:
    """List recent Baymax non-destructive git checkpoints."""
    top = _git_toplevel(cwd)
    if top is None:
        return {"ok": False, "error": "Not a git repository.", "checkpoints": []}
    rc, out, err = _run_bounded_cmd(
        [
            "git",
            "for-each-ref",
            f"--count={max(1, min(50, int(limit)))}",
            "--sort=-creatordate",
            "--format=%(refname:short)\t%(objectname:short)\t%(creatordate:iso8601)",
            "refs/baymax-checkpoints",
        ],
        top,
    )
    if rc != 0:
        return {"ok": False, "error": err or "git for-each-ref failed", "checkpoints": []}
    rows: list[dict[str, str]] = []
    for line in out.splitlines():
        parts = line.split("\t")
        if len(parts) >= 2:
            rows.append(
                {
                    "ref": parts[0].strip(),
                    "oid": parts[1].strip(),
                    "created": parts[2].strip() if len(parts) > 2 else "",
                }
            )
    return {"ok": True, "repo": str(top), "count": len(rows), "checkpoints": rows}


def restore_git_checkpoint(cwd: Path, ref: str = "") -> dict[str, Any]:
    """Restore tracked files from a saved checkpoint ref after saving a `pre-restore` backup."""
    top = _git_toplevel(cwd)
    if top is None:
        return {"ok": False, "error": "Not a git repository."}
    target_ref = ref.strip()
    if not target_ref:
        listing = list_git_checkpoints(top, limit=1)
        cps = listing.get("checkpoints") or []
        if not cps:
            return {"ok": False, "error": "No Baymax checkpoints saved yet."}
        target_ref = str(cps[0]["ref"])

    candidates = [target_ref]
    if not target_ref.startswith("refs/"):
        if target_ref.startswith("baymax-checkpoints/"):
            candidates.insert(0, f"refs/{target_ref}")
        else:
            candidates.insert(0, f"refs/baymax-checkpoints/{target_ref}")
    resolved_oid = ""
    for cand in candidates:
        rc_v, oid, _ = _run_bounded_cmd(["git", "rev-parse", "--verify", cand], top)
        if rc_v == 0 and oid:
            resolved_oid = oid.splitlines()[0].strip()
            break
    if not resolved_oid:
        return {"ok": False, "error": f"Unknown checkpoint ref: {target_ref!r}"}

    _, dirty_out, _ = _run_bounded_cmd(["git", "status", "--porcelain"], top)
    backup_ref = ""
    if dirty_out:
        bk = create_git_checkpoint(top, label="pre-restore")
        if bk.get("ok"):
            backup_ref = str(bk.get("ref") or "")

    rc_r, _, err_r = _run_bounded_cmd(
        ["git", "restore", "--source", resolved_oid, "--worktree", "--", "."],
        top,
        timeout_s=15.0,
    )
    if rc_r != 0:
        return {"ok": False, "error": err_r or "git restore failed", "safety_backup": backup_ref}
    return {
        "ok": True,
        "restored_ref": target_ref,
        "oid": resolved_oid[:8],
        "safety_backup": backup_ref or None,
        "repo": str(top),
    }


def _exec_git_info(args: dict[str, Any], cwd: Path) -> ToolResult:
    action = str(args.get("action") or "status").strip().lower()
    raw_path = str(args.get("path") or "").strip()
    target = _resolve_path(raw_path, cwd) if raw_path else cwd
    top = _git_toplevel(target if target.is_dir() else target.parent)
    if top is None:
        return ToolResult(False, "Not a git repository", "Error: not inside a git repository.")

    if action == "status":
        _, status_out, _ = _run_bounded_cmd(["git", "status", "--short", "--branch"], top)
        _, branch, _ = _run_bounded_cmd(["git", "rev-parse", "--abbrev-ref", "HEAD"], top)
        cps = list_git_checkpoints(top, limit=5)
        payload = {
            "ok": True,
            "repo": str(top),
            "branch": branch or "HEAD",
            "status": status_out or "clean",
            "checkpoints": cps.get("checkpoints") or [],
        }
        return ToolResult(True, f"git status ({branch or 'HEAD'})", _compact_json(payload, limit=5000))

    if action == "diff":
        ref = str(args.get("ref") or "").strip()
        if ref.startswith("-"):
            return ToolResult(False, "Invalid git ref", "Error: ref cannot start with '-'.")
        base_argv = ["git", "diff"]
        stat_argv = ["git", "diff", "--stat"]
        if ref:
            base_argv.append(ref)
            stat_argv.append(ref)
        if raw_path:
            base_argv.extend(["--", raw_path])
            stat_argv.extend(["--", raw_path])
        rc_s, stat_out, _ = _run_bounded_cmd(stat_argv, top)
        rc_d, diff_out, err_d = _run_bounded_cmd(base_argv, top, timeout_s=10.0)
        if rc_d != 0:
            return ToolResult(False, "git diff failed", err_d or "Error running git diff.")
        payload = {
            "ok": True,
            "repo": str(top),
            "stat": stat_out,
            "diff": _truncate(diff_out or "(no diff)", 5000),
        }
        return ToolResult(True, "git diff" + (f" {ref}" if ref else ""), _compact_json(payload, limit=6000))

    if action == "log":
        rc_l, log_out, err_l = _run_bounded_cmd(["git", "log", "-n", "15", "--oneline", "--decorate"], top)
        if rc_l != 0:
            return ToolResult(False, "git log failed", err_l or "Error running git log.")
        cps = list_git_checkpoints(top, limit=8)
        payload = {"ok": True, "repo": str(top), "commits": log_out.splitlines(), "checkpoints": cps.get("checkpoints") or []}
        return ToolResult(True, f"{len(payload['commits'])} commits", _compact_json(payload, limit=5000))

    if action == "checkpoint":
        res = create_git_checkpoint(top, label=str(args.get("message") or "agent"))
        if not res.get("ok"):
            return ToolResult(False, "checkpoint failed", json.dumps(res))
        return ToolResult(True, f"checkpoint {res['ref']} ({res['oid']})", _compact_json(res, limit=3000))

    if action == "restore":
        res = restore_git_checkpoint(top, ref=str(args.get("ref") or ""))
        if not res.get("ok"):
            return ToolResult(False, "restore failed", json.dumps(res))
        return ToolResult(True, f"restored {res['restored_ref']} ({res['oid']})", _compact_json(res, limit=3000))

    return ToolResult(False, f"Invalid git action {action!r}", "Error: action must be status, diff, log, checkpoint, or restore.")


def _read_thermal_and_battery() -> dict[str, Any]:
    zones: list[dict[str, Any]] = []
    therm_root = Path("/sys/class/thermal")
    if therm_root.is_dir():
        for z in sorted(therm_root.glob("thermal_zone*"))[:16]:
            try:
                ztype = (z / "type").read_text(encoding="utf-8", errors="replace").strip()
                raw_t = (z / "temp").read_text(encoding="utf-8", errors="replace").strip()
                zones.append({"zone": z.name, "type": ztype, "temp_c": round(int(raw_t) / 1000.0, 1)})
            except (OSError, ValueError):
                continue
    batteries: list[dict[str, Any]] = []
    ps_root = Path("/sys/class/power_supply")
    if ps_root.is_dir():
        for bat in sorted(ps_root.glob("BAT*"))[:4]:
            try:
                status = (bat / "status").read_text(encoding="utf-8", errors="replace").strip()
                cap = int((bat / "capacity").read_text(encoding="utf-8", errors="replace").strip())
                batteries.append({"name": bat.name, "status": status, "capacity_pct": cap})
            except (OSError, ValueError):
                continue
    return {"thermal_zones": zones, "batteries": batteries}


def _exec_system_logs(args: dict[str, Any], cwd: Path) -> ToolResult:
    scope = str(args.get("scope") or "overview").strip().lower()
    service = str(args.get("service") or "").strip()
    if service and not re.fullmatch(r"[A-Za-z0-9_.@-]{1,80}", service):
        return ToolResult(False, "Invalid service name", "Error: service contains unsupported characters.")
    lines = max(5, min(80, int(args.get("lines") or 30)))

    if scope == "thermal":
        data = _read_thermal_and_battery()
        return ToolResult(True, f"{len(data['thermal_zones'])} thermal zones", _compact_json({"ok": True, "scope": "thermal", **data}, limit=4500))

    if scope == "ports":
        rc, out, err = _run_bounded_cmd(["ss", "-tulpnH"], cwd)
        rows = out.splitlines()[:lines] if out else []
        return ToolResult(rc == 0, f"{len(rows)} listening sockets", _compact_json({"ok": rc == 0, "scope": "ports", "sockets": rows, "error": err}, limit=5000))

    if scope == "services":
        _, sys_out, _ = _run_bounded_cmd(["systemctl", "list-units", "--type=service", "--state=running,failed", "--no-pager", "--plain"], cwd)
        _, usr_out, _ = _run_bounded_cmd(["systemctl", "--user", "list-units", "--type=service", "--state=running,failed", "--no-pager", "--plain"], cwd)
        _, fail_out, _ = _run_bounded_cmd(["systemctl", "--failed", "--no-pager", "--plain"], cwd)
        payload = {
            "ok": True,
            "scope": "services",
            "failed": fail_out.splitlines()[:20],
            "system_services": sys_out.splitlines()[:lines],
            "user_services": usr_out.splitlines()[:lines],
        }
        return ToolResult(True, "systemd services", _compact_json(payload, limit=5500))

    if scope == "journal":
        argv = ["journalctl", "--no-pager", "-o", "short-iso", "-n", str(lines)]
        if service:
            argv.extend(["-u", service])
        rc, out, err = _run_bounded_cmd(argv, cwd)
        if not out and service:
            rc2, u_out, u_err = _run_bounded_cmd(["journalctl", "--user", "--no-pager", "-o", "short-iso", "-n", str(lines), "-u", service], cwd)
            if u_out:
                rc, out, err = rc2, u_out, u_err
        rows = out.splitlines()[-lines:] if out else []
        return ToolResult(bool(rows) or rc == 0, f"{len(rows)} journal lines", _compact_json({"ok": rc == 0, "scope": "journal", "service": service or None, "lines": rows, "error": err}, limit=6000))

    if scope == "overview":
        _, up_out, _ = _run_bounded_cmd(["uptime", "-p"], cwd)
        _, fail_out, _ = _run_bounded_cmd(["systemctl", "--failed", "--no-pager", "--plain"], cwd)
        _, j_out, _ = _run_bounded_cmd(["journalctl", "-p", "3", "-n", "12", "--no-pager", "-o", "short-iso"], cwd)
        therm = _read_thermal_and_battery()
        payload = {
            "ok": True,
            "scope": "overview",
            "uptime": up_out or "",
            "failed_units": fail_out.splitlines()[:12],
            "recent_errors": j_out.splitlines()[:12],
            **therm,
        }
        return ToolResult(True, "system diagnostics overview", _compact_json(payload, limit=5500))

    return ToolResult(False, f"Invalid scope {scope!r}", "Error: scope must be overview, journal, services, ports, or thermal.")


def _exec_system_info(cwd: Path) -> ToolResult:
    info = collect_structured_system_info(cwd)
    usage = shutil.disk_usage(cwd)
    free_gb = usage.free / 1e9
    return ToolResult(True, f"{free_gb:.1f} GB free", info)


def _shrink_strings_for_json(val: Any, max_str: int) -> Any:
    if isinstance(val, str):
        if len(val) <= max_str:
            return val
        return val[: max(24, max_str - 3)] + "..."
    if isinstance(val, list):
        return [_shrink_strings_for_json(item, max_str) for item in val]
    if isinstance(val, dict):
        return {k: _shrink_strings_for_json(v, max_str) for k, v in val.items()}
    return val


def _compact_json(obj: Any, *, limit: int = 4500) -> str:
    """Serialize compact valid JSON strictly within `limit` characters (trimming secondary lists before main content)."""
    raw = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
    if len(raw) <= limit:
        return raw
    if isinstance(obj, dict):
        trimmed_lists = dict(obj)
        for key in ("out_links", "headings", "code_blocks", "sources", "results"):
            seq = trimmed_lists.get(key)
            if isinstance(seq, list):
                copy_seq = list(seq)
                trimmed_lists[key] = copy_seq
                min_keep = 0 if key in ("out_links", "headings", "code_blocks") else 1
                while len(copy_seq) > min_keep and len(json.dumps(trimmed_lists, ensure_ascii=False, separators=(",", ":"))) > limit:
                    copy_seq.pop()
                if min_keep == 0 and not copy_seq:
                    trimmed_lists.pop(key, None)
        raw = json.dumps(trimmed_lists, ensure_ascii=False, separators=(",", ":"))
        if len(raw) <= limit:
            return raw
        obj = trimmed_lists
    for max_str in (2400, 1600, 1000, 600, 320, 180, 96):
        trimmed = _shrink_strings_for_json(obj, max_str)
        raw = json.dumps(trimmed, ensure_ascii=False, separators=(",", ":"))
        if len(raw) <= limit:
            return raw
    return json.dumps({"truncated": True, "preview": raw[: max(64, limit - 64)]}, ensure_ascii=False, separators=(",", ":"))


def _call_web_fn(fn: Any, *args: Any, **kwargs: Any) -> Any:
    try:
        params = inspect.signature(fn).parameters
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        filtered = kwargs if has_var_kw else {k: v for k, v in kwargs.items() if k in params and v is not None}
    except (TypeError, ValueError):
        filtered = {}
    return fn(*args, **filtered)


async def _exec_web_search(args: dict[str, Any], *, kb: Any = None) -> ToolResult:
    query = str(args.get("query") or "").strip()
    if not query:
        return ToolResult(False, "Empty query", "Error: query is required.")
    limit = max(1, min(8, int(args.get("max_results") or 6)))
    category = str(args.get("category") or "auto")
    domains = args.get("domains")
    domain_list = [str(d) for d in domains] if isinstance(domains, list) else None
    payload = await _call_web_fn(
        web_search_structured,
        query,
        max_results=limit,
        category=category,
        domains=domain_list,
        kb=kb,
    )
    compact_hits = []
    for h in payload["results"]:
        raw_u = str(h.get("url") or "")
        dom = str(h.get("domain") or "")
        title = str(h.get("title") or "")
        snippet = str(h.get("snippet") or "")[:180]
        item: dict[str, Any] = {
            "source": h.get("source"),
            "title": title,
            "url": shorten_redirect_url(raw_u, title=title, domain=dom, kb=kb),
            "snippet": snippet,
        }
        if dom and dom not in item["url"]:
            item["domain"] = dom
        pub = str(h.get("published_at") or "")
        if pub and pub not in snippet:
            item["date"] = pub
        compact_hits.append(item)
    slim = {
        "today": payload["today"],
        "category": payload["category"],
        "count": len(compact_hits),
        "results": compact_hits,
    }
    return ToolResult(True, f"{len(compact_hits)} results (JSON)", _compact_json(slim, limit=2800))


async def _exec_fetch_url(args: dict[str, Any], *, kb: Any = None) -> ToolResult:
    url = str(args.get("url") or "").strip()
    if not url:
        return ToolResult(False, "Empty URL", "Error: url is required.")
    focus_q = str(args.get("query") or "").strip()
    max_chars = max(400, min(6000, int(args.get("max_chars") or (1800 if focus_q else 2400))))
    try:
        res = await _call_web_fn(fetch_url, url, max_chars=max_chars, kb=kb, query=focus_q or None)
    except Exception as exc:
        return ToolResult(False, f"Fetch error: {exc}", json.dumps({"url": url, "error": str(exc)}))
    slim: dict[str, Any] = {
        "url": shorten_redirect_url(str(res["url"]), title=str(res.get("title") or ""), domain=str(res.get("domain") or ""), kb=kb),
        "status": res["status_code"],
        "title": res.get("title") or "",
        "content": res["content"],
    }
    if res.get("cached"):
        slim["cached"] = True
    if "usable" in res:
        slim["usable"] = bool(res["usable"])
    if res.get("blocked_challenge"):
        slim["blocked_challenge"] = True
    if res.get("scrape_warning"):
        slim["scrape_warning"] = str(res["scrape_warning"])[:320]
    if res.get("headings"):
        slim["headings"] = res["headings"][:6]
    if res.get("code_blocks"):
        slim["code_blocks"] = res["code_blocks"][:3]
    if res.get("out_links"):
        slim["out_links"] = res["out_links"][:4]
    badge = " cached" if res.get("cached") else ""
    is_ok = (
        res["status_code"] < 400
        and bool(res.get("usable", True))
        and not bool(res.get("blocked_challenge"))
    )
    return ToolResult(
        is_ok,
        f"HTTP {res['status_code']} ({res.get('domain', '')}){badge}",
        _compact_json(slim, limit=3400),
    )


async def _exec_web_research(args: dict[str, Any], *, kb: Any = None) -> ToolResult:
    query = str(args.get("query") or "").strip()
    if not query:
        return ToolResult(False, "Empty query", "Error: query is required.")
    max_sources = max(1, min(3, int(args.get("max_sources") or 2)))
    category = str(args.get("category") or "auto")
    domains = args.get("domains")
    domain_list = [str(d) for d in domains] if isinstance(domains, list) else None
    bundle = await _call_web_fn(
        web_research,
        query,
        max_sources=max_sources,
        category=category,
        domains=domain_list,
        kb=kb,
    )
    parts = [f"{bundle['succeeded']}/{bundle['fetched']} sources fetched"]
    if bundle.get("skipped_blocked"):
        parts.append(f"{bundle['skipped_blocked']} blocked skipped")
    if bundle.get("cached_pages"):
        parts.append(f"{bundle['cached_pages']} cached")
    return ToolResult(True, ", ".join(parts), _compact_json(bundle, limit=3800))


async def _download_with_checks(
    *,
    url: str,
    dst: Path,
    label: str,
    expected_size: int | None = None,
    expected_sha256: str | None = None,
) -> ToolResult:
    """Shared disk-headroom check, resumable Rich download, and optional streaming SHA256 verify."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    probe_size = expected_size if expected_size and expected_size > 0 else await probe_remote_size(url)
    free_bytes = shutil.disk_usage(dst.parent).free
    min_required = (probe_size or 0) + 512 * 1024 * 1024
    if probe_size and free_bytes < min_required:
        return ToolResult(
            False,
            "Insufficient disk space",
            _compact_json(
                {
                    "ok": False,
                    "error": f"Insufficient disk space: need {(min_required / 1e9):.2f} GB free, have {(free_bytes / 1e9):.2f} GB.",
                    "url": url,
                    "dest": str(dst),
                }
            ),
        )

    headers = _env_auth_headers_for_url(url)
    await asyncio.to_thread(
        _download_with_rich_progress,
        url=url,
        dst=dst,
        label=label,
        expected_size=probe_size,
        headers=headers or None,
    )
    actual_bytes = dst.stat().st_size if dst.is_file() else 0
    sha_ok: bool | None = None
    actual_sha: str | None = None
    if expected_sha256:
        sha_ok, actual_sha = await asyncio.to_thread(verify_file_sha256, dst, expected_sha256)
        if not sha_ok:
            return ToolResult(
                False,
                "SHA256 mismatch",
                _compact_json(
                    {
                        "ok": False,
                        "error": "SHA256 checksum verification failed",
                        "dest": str(dst),
                        "expected_sha256": expected_sha256.lower(),
                        "actual_sha256": actual_sha,
                        "bytes": actual_bytes,
                    }
                ),
            )
    return ToolResult(
        True,
        f"Downloaded {dst.name} ({actual_bytes / (1024 * 1024):.1f} MiB)" + (" [sha256 ok]" if sha_ok else ""),
        _compact_json(
            {
                "ok": True,
                "url": url,
                "dest": str(dst),
                "bytes": actual_bytes,
                "sha256_verified": sha_ok,
                "sha256": actual_sha or expected_sha256,
            }
        ),
    )


async def _exec_hf_hub(args: dict[str, Any], cwd: Path) -> ToolResult:
    action = str(args.get("action") or "inspect").strip().lower()
    repo_id = str(args.get("repo_id") or "").strip()
    revision = str(args.get("revision") or "main").strip() or "main"
    if not repo_id:
        return ToolResult(False, "Missing repo_id", "Error: repo_id is required.")

    if action == "inspect":
        try:
            info = await hf_inspect_repo(
                repo_id,
                revision=revision,
                pattern=str(args.get("pattern") or ""),
                limit=int(args.get("limit") or 25),
            )
        except (ValueError, Exception) as exc:
            return ToolResult(False, f"HF inspect error: {exc}", json.dumps({"ok": False, "error": str(exc)}))
        if not info.get("ok"):
            return ToolResult(False, str(info.get("error") or "HF inspect failed"), json.dumps(info))
        return ToolResult(
            True,
            f"{info['total_matching_files']} files in {info['repo_id']}",
            _compact_json(info, limit=5500),
        )

    if action == "download":
        filename = str(args.get("filename") or "").strip().lstrip("/")
        if not filename:
            return ToolResult(False, "Missing filename", "Error: `filename` is required when action='download'.")
        info = await hf_inspect_repo(repo_id, revision=revision, pattern=Path(filename).name, limit=40)
        matched = None
        if info.get("ok"):
            for item in info.get("files") or []:
                if item.get("filename") == filename:
                    matched = item
                    break
        raw_dest = str(args.get("dest_dir") or "").strip()
        if raw_dest:
            dest_root = _resolve_path(raw_dest, cwd)
        else:
            slug = repo_id.split("/")[-1].lower()
            dest_root = EnginePaths.discover().root / "models" / slug
        dst = (dest_root / Path(filename).name).resolve()
        dl_url = f"https://huggingface.co/{repo_id}/resolve/{revision}/{filename}"
        exp_size = int(matched["size"]) if matched and matched.get("size") else None
        exp_sha = str(matched["sha256"]) if matched and matched.get("sha256") else None
        try:
            return await _download_with_checks(
                url=dl_url,
                dst=dst,
                label=Path(filename).name,
                expected_size=exp_size,
                expected_sha256=exp_sha,
            )
        except Exception as exc:
            return ToolResult(False, f"HF download failed: {exc}", json.dumps({"ok": False, "error": str(exc)}))

    return ToolResult(False, f"Invalid action {action!r}", "Error: action must be 'inspect' or 'download'.")


async def _exec_http_download(args: dict[str, Any], cwd: Path) -> ToolResult:
    url = str(args.get("url") or "").strip()
    if not url:
        return ToolResult(False, "Missing url", "Error: url is required.")
    raw_dest = str(args.get("dest") or "").strip()
    fallback_name = Path(url.split("?")[0]).name or "download.bin"
    if not raw_dest:
        dst = (cwd / fallback_name).resolve()
    else:
        cand = _resolve_path(raw_dest, cwd)
        dst = (cand / fallback_name) if cand.is_dir() else cand
    sha = str(args.get("sha256") or "").strip() or None
    try:
        return await _download_with_checks(url=url, dst=dst, label=dst.name, expected_sha256=sha)
    except Exception as exc:
        return ToolResult(False, f"Download error: {exc}", json.dumps({"ok": False, "error": str(exc)}))


async def _exec_workload_run(args: dict[str, Any], cwd: Path, *, sandbox_mode: str = "off") -> ToolResult:
    cmd = str(args.get("command") or "").strip()
    if not cmd:
        return ToolResult(False, "Empty workload command", "Error: command is required.")
    probes_raw = args.get("probe_commands")
    probes = [str(p) for p in probes_raw] if isinstance(probes_raw, list) else None
    res = await run_system_workload(
        cmd,
        cwd,
        ready_url=str(args.get("ready_url") or ""),
        probe_commands=probes,
        startup_timeout_s=float(args.get("startup_timeout_s") or 12.0),
        run_timeout_s=float(args.get("run_timeout_s") or 25.0),
        sandbox_mode=sandbox_mode,
    )
    ok = bool(res.get("ok"))
    summary = ("workload ok" if ok else f"workload failed (exit {res.get('exit_code')})") + f" ({res.get('elapsed_s')}s)"
    return ToolResult(ok, summary, _compact_json(res, limit=5500))


async def _exec_http_api(args: dict[str, Any]) -> ToolResult:
    url = str(args.get("url") or "").strip()
    if not url:
        return ToolResult(False, "Missing url", "Error: url is required.")
    method = str(args.get("method") or "GET").strip().upper()
    params = args.get("params") if isinstance(args.get("params"), dict) else None
    headers = args.get("headers") if isinstance(args.get("headers"), dict) else None
    use_env_auth = bool(args.get("use_env_auth", True))
    try:
        res = await http_api_request(
            url,
            method=method,
            headers=headers,
            params=params,
            json_body=args.get("json_body"),
            use_env_auth=use_env_auth,
        )
    except Exception as exc:
        return ToolResult(False, f"HTTP API error: {exc}", json.dumps({"ok": False, "error": str(exc)}))
    return ToolResult(
        bool(res.get("ok")),
        f"{method} {res.get('status_code')}",
        _compact_json(res, limit=6000),
    )


def _exec_read_symbol(args: dict[str, Any], cwd: Path) -> ToolResult:
    from .intelligence import extract_symbol_source

    target = _resolve_path(args.get("path"), cwd)
    symbol = str(args.get("symbol") or "").strip()
    if not symbol:
        return ToolResult(False, "Empty symbol", "Error: symbol cannot be empty.")
    res = extract_symbol_source(target, symbol)
    if res.get("found"):
        return ToolResult(
            True,
            f"{res['symbol']} ({res['start_line']}-{res['end_line']}) in {target.name}",
            _compact_json(res, limit=6500),
        )
    msg = str(res.get("error") or f"Symbol `{symbol}` not found")
    return ToolResult(False, msg, _compact_json(res, limit=2500))


def _exec_find_references(args: dict[str, Any], cwd: Path) -> ToolResult:
    from .intelligence import find_symbol_references

    target = _resolve_path(args.get("path"), cwd)
    symbol = str(args.get("symbol") or "").strip()
    if not symbol:
        return ToolResult(False, "Empty symbol", "Error: symbol cannot be empty.")
    res = find_symbol_references(symbol, target)
    return ToolResult(
        True,
        f"{res['total_hits']} ref(s) in {res['files_matched']} file(s)",
        _compact_json(res, limit=6500),
    )


async def execute_tool(
    name: str,
    args: dict[str, Any],
    cwd: Path,
    *,
    memory: BaymaxMemoryStore | None = None,
    undo_stack: FileUndoStack | None = None,
    file_state: dict[Path, tuple[int, int]] | None = None,
    sandbox_mode: str = "off",
    on_output: Callable[[str], None] | None = None,
    job_manager: JobManager | None = None,
    on_job_complete: Callable[[Any], None] | None = None,
    worker_runner: Callable[[dict[str, Any]], Awaitable[ToolResult]] | None = None,
) -> ToolResult:
    """Execute one named tool safely inside `cwd`."""
    if name == "list_dir":
        return await asyncio.to_thread(_exec_list_dir, args, cwd)
    if name == "read_file":
        return await asyncio.to_thread(_exec_read_file, args, cwd, file_state=file_state)
    if name == "read_symbol":
        return await asyncio.to_thread(_exec_read_symbol, args, cwd)
    if name == "find_references":
        return await asyncio.to_thread(_exec_find_references, args, cwd)
    if name == "spawn_worker":
        if worker_runner is None:
            return ToolResult(False, "No worker runner configured", "Error: spawn_worker requires an active agent session.")
        return await worker_runner(args)
    if name == "search_files":
        return await asyncio.to_thread(_exec_search_files, args, cwd)
    if name == "write_file":
        return _exec_write_file(args, cwd, undo_stack=undo_stack, file_state=file_state, memory=memory)
    if name == "edit_file":
        return _exec_edit_file(args, cwd, undo_stack=undo_stack, file_state=file_state, memory=memory)
    if name == "edit_symbol":
        return _exec_edit_symbol(args, cwd, undo_stack=undo_stack, file_state=file_state, memory=memory)
    if name == "multi_edit":
        return _exec_multi_edit(args, cwd, undo_stack=undo_stack, file_state=file_state, memory=memory)
    if name == "run_command":
        return await _exec_run_command(
            args,
            cwd,
            sandbox_mode=sandbox_mode,
            on_output=on_output,
            job_manager=job_manager,
            on_job_complete=on_job_complete,
        )
    if name == "job_status":
        return await _exec_job_status(args, job_manager)
    if name == "run_checks":
        return await _exec_run_checks(args, cwd, sandbox_mode=sandbox_mode, on_output=on_output)
    if name == "system_info":
        return await asyncio.to_thread(_exec_system_info, cwd)
    if name == "git_info":
        return await asyncio.to_thread(_exec_git_info, args, cwd)
    if name == "system_logs":
        return await asyncio.to_thread(_exec_system_logs, args, cwd)
    if name == "load_tools":
        raw_groups = args.get("groups") if isinstance(args.get("groups"), list) else []
        valid_groups = [str(g).strip().lower() for g in raw_groups if str(g).strip().lower() in (*TOOL_GROUPS, "all")]
        if not valid_groups:
            return ToolResult(False, "No valid tool groups specified", f"Error: choose from {list(TOOL_GROUPS)} or 'all'.")
        unlocked_names = sorted(
            {
                str((t.get("function") or {}).get("name") or "")
                for t in get_tool_schemas(valid_groups)
                if str((t.get("function") or {}).get("name") or "") not in CORE_TOOL_NAMES
            }
        )
        return ToolResult(
            True,
            f"unlocked {', '.join(valid_groups)}",
            json.dumps({"ok": True, "groups": valid_groups, "unlocked_tools": unlocked_names}),
        )
    web_kb = memory.kb if memory is not None else None
    if name == "web_search":
        return await _exec_web_search(args, kb=web_kb)
    if name == "fetch_url":
        return await _exec_fetch_url(args, kb=web_kb)
    if name == "web_research":
        return await _exec_web_research(args, kb=web_kb)
    if name == "hf_hub":
        return await _exec_hf_hub(args, cwd)
    if name == "http_download":
        return await _exec_http_download(args, cwd)
    if name == "http_api":
        return await _exec_http_api(args)
    if name == "workload_run":
        return await _exec_workload_run(args, cwd, sandbox_mode=sandbox_mode)
    store = memory or BaymaxMemoryStore()
    if name == "kb_index":
        target = _resolve_path(args.get("path"), cwd)
        kind = str(args.get("source_kind") or "workspace").strip() or "workspace"
        res = await asyncio.to_thread(store.kb.index_path, target, source_kind=kind)
        if not res.get("ok"):
            return ToolResult(False, str(res.get("error") or "KB index failed"), json.dumps(res))
        return ToolResult(
            True,
            f"indexed {res['indexed']} ({res['skipped']} cached, {res['total_chunks']} chunks)",
            _compact_json(res, limit=3000),
        )
    if name == "retrieve_raw":
        ref_id = str(args.get("ref_id") or "").strip()
        if not ref_id:
            return ToolResult(False, "Empty ref_id", "Error: ref_id is required.")
        try:
            s_ln = int(args["start_line"]) if args.get("start_line") is not None else None
            e_ln = int(args["end_line"]) if args.get("end_line") is not None else None
        except (TypeError, ValueError):
            return ToolResult(False, "Invalid line range", "Error: start_line and end_line must be integers.")
        res = await asyncio.to_thread(
            store.kb.query_ccr_blob,
            ref_id,
            query=str(args.get("query") or ""),
            start_line=s_ln,
            end_line=e_ln,
        )
        return ToolResult(
            bool(res.get("ok")),
            f"{ref_id} ({res.get('total_lines', 0)} lines)" if res.get("ok") else str(res.get("error") or "not found"),
            json.dumps(res, ensure_ascii=False),
        )
    if name == "kb_search":
        ref_id = str(args.get("ref_id") or "").strip()
        query = str(args.get("query") or "").strip()
        if ref_id:
            res = await asyncio.to_thread(store.kb.query_ccr_blob, ref_id, query=query)
            return ToolResult(
                bool(res.get("ok")),
                f"{ref_id} ({res.get('matches', res.get('total_lines', 0))} hits)" if res.get("ok") else str(res.get("error") or "not found"),
                json.dumps(res, ensure_ascii=False),
            )
        if not query:
            return ToolResult(False, "Empty KB query", "Error: query is required.")
        try:
            limit = max(1, min(10, int(args.get("limit") or 5)))
        except (TypeError, ValueError):
            return ToolResult(False, "Invalid limit", "Error: limit must be an integer.")
        kind = str(args.get("source_kind") or "all").strip() or "all"
        hits = await asyncio.to_thread(store.kb.search, query, limit=limit, source_kind=kind)
        return ToolResult(
            True,
            f"{len(hits)} KB matches",
            _compact_json({"query": query, "count": len(hits), "results": hits}, limit=4500),
        )
    if name == "repo_map":
        target = _resolve_path(args.get("path"), cwd)
        query = str(args.get("query") or "").strip()
        try:
            max_files = max(5, min(60, int(args.get("max_files") or 35)))
        except (TypeError, ValueError):
            return ToolResult(False, "Invalid max_files", "Error: max_files must be an integer.")
        rm = await asyncio.to_thread(store.kb.repo_map, target, query=query, max_files=max_files)
        return ToolResult(
            True,
            f"{rm['files_mapped']}/{rm['total_symbol_files']} files mapped",
            _compact_json(rm, limit=4500),
        )
    if name == "remember_fact":
        res = store.remember_fact(
            str(args.get("key") or ""),
            str(args.get("value") or ""),
            str(args.get("category") or "general"),
        )
        return ToolResult(True, f"Remembered {res['key']}", json.dumps(res, indent=2))
    if name == "recall_memory":
        res = store.recall(str(args.get("query") or ""))
        return ToolResult(
            True,
            f"{len(res['facts'])} facts, {len(res['lessons'])} lessons",
            _truncate(json.dumps(res, indent=2, ensure_ascii=False)),
        )
    if name == "save_lesson":
        res = store.save_lesson(str(args.get("title") or ""), str(args.get("takeaway") or ""))
        return ToolResult(True, f"Saved lesson: {res['title']}", json.dumps(res, indent=2, ensure_ascii=False))
    return ToolResult(False, f"Unknown tool: {name}", f"Error: unknown tool {name!r}.")
