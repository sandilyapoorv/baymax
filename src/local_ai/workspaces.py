"""Workspace / Project / Scratch / System-Wide mode management for Baymax.

Three clean operating modes:
  - `scratch` (no-project mode): creates a random-named folder inside a configurable
    projects root (`BAYMAX_PROJECTS_DIR` or saved config, default `~/BaymaxProjects`)
    so experiments stay isolated and fully mapped inside `kb.db`.
  - `project`: opens an explicit project directory, indexes it into `kb.db`, and
    pins its AST context so Baymax understands the full repo.
  - `system` (all-chat mode): sets `cwd` to `$HOME` for unrestricted system-wide
    tasks (app installs, hardware checks, file organization, web research).
"""

from __future__ import annotations

import json
import os
import secrets
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

WorkspaceMode = Literal["scratch", "project", "system"]

_CONFIG_NAME = "workspaces.json"
_MARKER_NAME = ".baymax-workspace.json"
_DEFAULT_ROOT = Path.home() / "BaymaxProjects"


@dataclass(frozen=True)
class WorkspaceState:
    mode: WorkspaceMode
    path: Path
    projects_root: Path

    @property
    def label(self) -> str:
        if self.mode == "system":
            return "system"
        if self.mode == "scratch":
            return f"scratch:{self.path.name}"
        return f"proj:{self.path.name}"


def load_projects_root(state_root: Path) -> Path:
    env_dir = os.environ.get("BAYMAX_PROJECTS_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    cfg = state_root / _CONFIG_NAME
    if cfg.is_file():
        try:
            data = json.loads(cfg.read_text(encoding="utf-8"))
            raw = str(data.get("projects_root") or "").strip()
            if raw:
                return Path(raw).expanduser().resolve()
        except (OSError, ValueError):
            pass
    return _DEFAULT_ROOT.resolve()


def save_projects_root(state_root: Path, new_root: Path) -> Path:
    resolved = new_root.expanduser().resolve()
    resolved.mkdir(parents=True, exist_ok=True)
    cfg = state_root / _CONFIG_NAME
    cfg.parent.mkdir(parents=True, exist_ok=True)
    payload = {}
    if cfg.is_file():
        try:
            payload = json.loads(cfg.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            payload = {}
    payload["projects_root"] = str(resolved)
    payload["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    cfg.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return resolved


def create_scratch_workspace(state_root: Path, *, name: str = "") -> WorkspaceState:
    root = load_projects_root(state_root)
    root.mkdir(parents=True, exist_ok=True)
    slug = "".join(ch for ch in (name or "").strip().lower() if ch.isalnum() or ch in ("-", "_")).strip("-_")
    rid = secrets.token_hex(3)
    stamp = time.strftime("%Y%m%d")
    folder_name = f"{slug}-{rid}" if slug else f"scratch-{stamp}-{rid}"
    target = root / folder_name
    while target.exists():
        target = root / f"{slug or 'scratch'}-{stamp}-{secrets.token_hex(3)}"
    target.mkdir(parents=True, exist_ok=True)
    marker = {
        "mode": "scratch",
        "name": target.name,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    (target / _MARKER_NAME).write_text(json.dumps(marker, indent=2) + "\n", encoding="utf-8")
    return WorkspaceState(mode="scratch", path=target.resolve(), projects_root=root)


def open_project_workspace(state_root: Path, path: Path) -> WorkspaceState:
    root = load_projects_root(state_root)
    target = path.expanduser().resolve()
    if not target.is_dir():
        raise FileNotFoundError(f"Project directory does not exist: {target}")
    return WorkspaceState(mode="project", path=target, projects_root=root)


def system_workspace(state_root: Path) -> WorkspaceState:
    root = load_projects_root(state_root)
    return WorkspaceState(mode="system", path=Path.home().resolve(), projects_root=root)


def detect_workspace_mode(state_root: Path, cwd: Path) -> WorkspaceState:
    root = load_projects_root(state_root)
    resolved = cwd.resolve()
    marker = resolved / _MARKER_NAME
    if marker.is_file():
        return WorkspaceState(mode="scratch", path=resolved, projects_root=root)
    if resolved == Path.home().resolve():
        return WorkspaceState(mode="system", path=resolved, projects_root=root)
    if (resolved / ".git").is_dir() or (resolved / "pyproject.toml").is_file() or (resolved / "package.json").is_file():
        return WorkspaceState(mode="project", path=resolved, projects_root=root)
    return WorkspaceState(mode="system", path=resolved, projects_root=root)


def list_projects(state_root: Path) -> list[dict[str, str]]:
    root = load_projects_root(state_root)
    if not root.is_dir():
        return []
    def _safe_mtime(p: Path) -> float:
        try:
            return p.stat().st_mtime
        except OSError:
            return 0.0

    out: list[dict[str, str]] = []
    for p in sorted(root.iterdir(), key=_safe_mtime, reverse=True):
        if not p.is_dir() or p.name.startswith("."):
            continue
        mode = "scratch" if (p / _MARKER_NAME).is_file() else "project"
        out.append({"name": p.name, "mode": mode, "path": str(p.resolve())})
    return out[:30]
