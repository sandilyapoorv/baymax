"""Headless JSON-line IPC backend bridging the native Qt6 GUI to the real Baymax core.

Runs inside `.venv/bin/python` so the GUI (`gui_app.py`, running under system Python's
PySide6 6.11) reuses 100% of `BaymaxTerminalApp`, tools, Headroom, grounding, PhaseGuard,
Goldfish, permissions, workspaces, and `engine.py` with zero open network ports and zero
duplicated agent logic.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import io
import json
import os
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from rich.console import Console

from .app import BRAND_NAME, BaymaxTerminalApp, DIVI_RICH_THEME
from .discipline import GateSpec, load_gates, save_gates
from .engine import (
    DEFAULT_HOST,
    DEFAULT_PORT,
    DEFAULT_PROFILE,
    ProfileName,
    engine_status_snapshot,
    probe_health,
    start_engine,
    stop_engine,
)
from .hardware import discover_topology, pin_process_to_cpus
from .memory import BaymaxMemoryStore
from .permissions import PermissionMode
from .workspaces import (
    create_scratch_workspace,
    detect_workspace_mode,
    list_projects,
    load_projects_root,
    open_project_workspace,
    system_workspace,
)


def _safe_rss_mb(pid: int | None = None) -> float:
    """Read process RSS in MiB from /proc/<pid>/status."""
    target = "self" if pid is None else str(pid)
    try:
        for ln in Path(f"/proc/{target}/status").read_text(encoding="utf-8").splitlines():
            if ln.startswith("VmRSS:"):
                return round(int(ln.split()[1]) / 1024.0, 1)
    except (OSError, ValueError, IndexError):
        pass
    return 0.0


class BaymaxGuiBackend:
    """Owns one `BaymaxTerminalApp` instance and speaks JSON lines over stdin/stdout."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self._out_lock = threading.Lock()
        self._real_stdout = sys.stdout
        self._discard_buf = io.StringIO()
        self._console = Console(file=self._discard_buf, force_terminal=False, width=100, theme=DIVI_RICH_THEME)
        self._loop: asyncio.AbstractEventLoop | None = None
        self._shutdown_ev: asyncio.Event | None = None
        self._active_task: asyncio.Task[None] | None = None
        self._pending_approvals: dict[str, asyncio.Future[tuple[str, str]]] = {}
        self._is_default_local = args.url.rstrip("/") == f"http://{DEFAULT_HOST}:{DEFAULT_PORT}"
        self._auto_started = False
        self._cleaned_up = False
        self._engine_busy = False

        self.memory = BaymaxMemoryStore()
        if getattr(args, "all_chat", False):
            ws = system_workspace(self.memory.root)
        elif getattr(args, "scratch", False):
            ws = create_scratch_workspace(self.memory.root)
        elif getattr(args, "project", None):
            ws = open_project_workspace(self.memory.root, Path(args.project))
        else:
            ws = detect_workspace_mode(self.memory.root, Path(args.cwd))
        if ws.mode in ("project", "scratch") and (getattr(args, "project", None) or getattr(args, "scratch", False)):
            with contextlib.suppress(Exception):
                self.memory.kb.index_path(ws.path, source_kind="workspace")

        self.app = BaymaxTerminalApp(
            base_url=args.url,
            api_key=args.api_key,
            model=args.model,
            cwd=ws.path,
            thinking=args.thinking,
            mode=PermissionMode(args.mode),
            profile=args.profile,
            console=self._console,
            approval_handler=self._approval_handler,
            memory_store=self.memory,
            workspace_state=ws,
            gui_emit=self.emit,
        )

    def emit(self, event: dict[str, Any]) -> None:
        line = json.dumps(event, ensure_ascii=False, default=str)
        with self._out_lock:
            try:
                self._real_stdout.write(line + "\n")
                self._real_stdout.flush()
            except (OSError, ValueError):
                pass

    async def _approval_handler(
        self,
        tool_name: str,
        args: dict[str, Any],
        headline: str,
        body: str,
    ) -> tuple[str, str]:
        loop = asyncio.get_running_loop()
        rid = uuid.uuid4().hex[:10]
        fut: asyncio.Future[tuple[str, str]] = loop.create_future()
        self._pending_approvals[rid] = fut
        self.emit(
            {
                "type": "approval_request",
                "request_id": rid,
                "tool_name": tool_name,
                "headline": headline,
                "body": (body or "")[:4000],
                "mode": self.app.policy.mode.value,
            }
        )
        try:
            return await fut
        except asyncio.CancelledError:
            return "deny", "Cancelled by user."
        finally:
            self._pending_approvals.pop(rid, None)

    def _build_state(self) -> dict[str, Any]:
        snap: dict[str, Any] = {}
        if self._is_default_local:
            with contextlib.suppress(Exception):
                snap = engine_status_snapshot(port=DEFAULT_PORT)
        gates = []
        with contextlib.suppress(Exception):
            gates = [{"id": g.id, "cmd": g.cmd, "expect_exit": g.expect_exit} for g in load_gates(self.app.cwd)]
        convs = []
        with contextlib.suppress(Exception):
            convs = self.memory.list_conversations(limit=30)
        projects = []
        with contextlib.suppress(Exception):
            projects = list_projects(self.memory.root)
        facts = self.memory.load_facts()
        lessons = self.memory.load_lessons()
        return {
            "type": "state",
            "brand": BRAND_NAME,
            "online": bool(self.app.status.online),
            "engine_busy": self._engine_busy,
            "model_id": self.app.status.model_id or self.app.configured_model or "baymax_v1_35b",
            "profile": self.app.profile_name,
            "rss_gb": self.app.status.rss_gb,
            "backend_rss_mb": _safe_rss_mb(),
            "decode_tok_s": round(self.app.last_decode_tok_s, 1) if self.app.last_decode_tok_s else None,
            "ttft_s": round(self.app.last_ttft_s, 2) if self.app.last_ttft_s else None,
            "ctx_pct": self.app._context_usage_pct(),
            "thinking": self.app.thinking_level,
            "show_thinking": bool(self.app.show_thinking),
            "mode": self.app.policy.mode.value,
            "sandbox_mode": self.app.sandbox_mode,
            "plan_mode": self.app.plan_mode,
            "deep_mode": self.app.deep_mode,
            "workspace": {
                "mode": self.app.workspace.mode,
                "label": self.app.workspace.label,
                "path": str(self.app.cwd),
                "projects_root": str(load_projects_root(self.memory.root)),
            },
            "session_id": self.memory.session_id,
            "conversations": convs,
            "projects": projects,
            "gates": gates,
            "undo_count": len(self.app.undo_stack.entries),
            "memory_counts": {"facts": len(facts), "lessons": len(lessons)},
            "running": bool(self._active_task is not None and not self._active_task.done()),
            "engine_snapshot": {
                "running": bool(snap.get("running", self.app.status.online)),
                "rss_gb": snap.get("rss_gb") or self.app.status.rss_gb,
            },
        }

    def emit_state(self) -> None:
        self.emit(self._build_state())

    async def _start_engine_async(self) -> None:
        if not self._is_default_local or self._engine_busy:
            return
        self._engine_busy = True
        self.emit({"type": "status", "text": f"Starting {BRAND_NAME} engine ({self.app.profile_name})…"})
        self.emit_state()
        try:
            if probe_health(self.args.url, timeout_s=1.0) is None:
                res = await asyncio.to_thread(
                    start_engine,
                    profile_name=self.app.profile_name,
                    attached=not self.args.keep_daemon,
                    parent_pid=os.getpid(),
                )
                self._auto_started = True
                for w in res.get("warnings") or []:
                    self.emit({"type": "note", "text": f"Warning: {w}", "style": "warn"})
            await self.app.poll_server()
            if self.app.status.online:
                self.app._schedule_prefix_warm()
        except Exception as exc:
            self.emit({"type": "note", "text": f"Engine start failed: {exc}", "style": "err"})
        finally:
            self._engine_busy = False
            self.emit({"type": "status", "text": ""})
            self.emit_state()

    async def _stop_engine_async(self) -> None:
        if not self._is_default_local or self._engine_busy:
            return
        self._engine_busy = True
        self.emit({"type": "status", "text": "Stopping engine and freeing RAM…"})
        self.emit_state()
        try:
            await self.app._cancel_prefix_warm()
            await asyncio.to_thread(stop_engine, port=DEFAULT_PORT)
            self._auto_started = False
            await self.app.poll_server()
            self.emit({"type": "note", "text": f"[{BRAND_NAME}] engine stopped — RAM released.", "style": "muted"})
        finally:
            self._engine_busy = False
            self.emit({"type": "status", "text": ""})
            self.emit_state()

    def _run_background_input(self, coro: Any) -> None:
        if self._active_task is not None and not self._active_task.done():
            self.emit({"type": "note", "text": "Wait for the current response or click Stop first.", "style": "warn"})
            return

        async def _wrap() -> None:
            try:
                await coro
            except asyncio.CancelledError:
                pass
            except Exception as exc:
                self.emit({"type": "note", "text": f"Error: {exc}", "style": "err"})
            finally:
                self.emit({"type": "status", "text": ""})
                self.emit_state()

        self._active_task = asyncio.create_task(_wrap())
        self.emit_state()

    def _stop_active(self) -> None:
        for rid, fut in list(self._pending_approvals.items()):
            if not fut.done():
                fut.set_result(("deny", "Stopped by user."))
            self._pending_approvals.pop(rid, None)
        if self.app._active_turn_task is not None and not self.app._active_turn_task.done():
            self.app._active_turn_task.cancel()
        elif self._active_task is not None and not self._active_task.done():
            self._active_task.cancel()

    async def handle_command(self, msg: dict[str, Any]) -> None:
        cmd = str(msg.get("cmd") or "").strip().lower()
        if cmd == "ping":
            self.emit({"type": "pong", "ts": time.time()})
            return

        if cmd == "refresh_status":
            with contextlib.suppress(Exception):
                await self.app.poll_server()
            self.emit_state()
            return

        if cmd == "send":
            text = str(msg.get("text") or "").strip()
            if not text:
                return
            if not text.startswith("/"):
                self.emit({"type": "user_message", "text": text})
            self._run_background_input(self.app.handle_user_input(text))
            return

        if cmd == "stop":
            self._stop_active()
            return

        if cmd == "approval":
            rid = str(msg.get("request_id") or "")
            choice = str(msg.get("choice") or "deny").strip().lower()
            if choice not in ("once", "always", "deny"):
                choice = "deny"
            fut = self._pending_approvals.get(rid)
            if fut is not None and not fut.done():
                fut.set_result((choice, "" if choice != "deny" else "Denied by user."))
            return

        if cmd == "new_chat":
            self._stop_active()
            self.app.messages.clear()
            self.app.last_answer = ""
            self.app.last_reasoning = ""
            self.app._reset_session_prefix()
            self.memory.start_new_session()
            self.emit({"type": "chat_loaded", "session_id": self.memory.session_id, "messages": []})
            self.emit_state()
            return

        if cmd == "load_chat":
            sid = str(msg.get("session_id") or "").strip()
            if not sid:
                return
            self._stop_active()
            loaded = self.memory.load_conversation(sid)
            self.app.messages = list(loaded)
            self.app._reset_session_prefix()
            self.emit({"type": "chat_loaded", "session_id": sid, "messages": loaded})
            self.emit_state()
            return

        if cmd == "delete_chat":
            sid = str(msg.get("session_id") or "").strip()
            fp = self.memory.chats_dir / f"{sid}.jsonl"
            if sid and fp.is_file() and fp.resolve().parent == self.memory.chats_dir.resolve():
                with contextlib.suppress(OSError):
                    fp.unlink()
            if sid == self.memory.session_id:
                self.app.messages.clear()
                self.app._reset_session_prefix()
                self.memory.start_new_session()
                self.emit({"type": "chat_loaded", "session_id": self.memory.session_id, "messages": []})
            self.emit_state()
            return

        if cmd == "set_thinking":
            lvl = str(msg.get("value") or "auto").strip().lower()
            await self.app.handle_slash(f"/thinking {lvl}")
            self.emit_state()
            return

        if cmd == "set_mode":
            mode_val = str(msg.get("value") or "auto-read").strip().lower()
            await self.app.handle_slash(f"/mode {mode_val}")
            self.emit_state()
            return

        if cmd == "set_sandbox":
            sb = str(msg.get("value") or "off").strip().lower()
            await self.app.handle_slash(f"/sandbox {sb}")
            self.emit_state()
            return

        if cmd == "toggle_think_view":
            self.app.toggle_thinking_view()
            self.emit_state()
            return

        if cmd == "switch_workspace":
            kind = str(msg.get("kind") or "all").strip().lower()
            raw_path = str(msg.get("path") or "").strip()
            if kind == "all":
                await self.app.handle_slash("/all")
            elif kind == "scratch":
                self._run_background_input(self.app.handle_slash(f"/project new {raw_path}".strip()))
                return
            elif kind == "project" and raw_path:
                self._run_background_input(self.app.handle_slash(f"/project open {raw_path}"))
                return
            self.emit_state()
            return

        if cmd == "index_workspace":
            target = str(msg.get("path") or str(self.app.cwd)).strip()
            self._run_background_input(self.app.handle_slash(f"/kb index {target}"))
            return

        if cmd == "map_workspace":
            self._run_background_input(self.app.handle_slash("/map"))
            return

        if cmd == "copy_text":
            txt = str(msg.get("text") or "")
            if txt:
                self.app.last_answer = txt
                await self.app.handle_slash("/copy")
            return

        if cmd == "undo":
            await self.app.handle_slash("/undo")
            self.emit_state()
            return

        if cmd == "gates_run":
            self._run_background_input(self.app.handle_slash("/gates run"))
            return

        if cmd == "gates_add":
            gate_cmd = str(msg.get("command") or "").strip()
            if gate_cmd:
                gates = load_gates(self.app.cwd)
                gates.append(GateSpec(id=f"gate_{len(gates) + 1}", cmd=gate_cmd, expect_exit=0))
                save_gates(self.app.cwd, gates)
                self.emit({"type": "note", "text": f"Saved gate: {gate_cmd}", "style": "ok"})
            self.emit_state()
            return

        if cmd == "gates_clear":
            await self.app.handle_slash("/gates clear")
            self.emit_state()
            return

        if cmd == "goldfish":
            focus = str(msg.get("focus") or "").strip()
            self._run_background_input(self.app.handle_slash(f"/goldfish {focus}".strip()))
            return

        if cmd == "reset_brain":
            self._stop_active()
            removed = self.memory.reset_brain()
            self.app.messages.clear()
            self.app.last_answer = ""
            self.app.last_reasoning = ""
            self.app._reset_session_prefix()
            self.app.file_state.clear()
            self.app.undo_stack.clear()
            self.emit({"type": "chat_loaded", "session_id": self.memory.session_id, "messages": []})
            self.emit(
                {
                    "type": "note",
                    "text": (
                        f"[{BRAND_NAME}] brain reset complete — cleared "
                        f"{removed['chats']} chat(s), {removed['lessons']} lesson file(s), "
                        f"{removed['facts']} fact file(s), and KB cache."
                    ),
                    "style": "ok",
                }
            )
            self.emit_state()
            return

        if cmd == "engine_start":
            asyncio.create_task(self._start_engine_async())
            return

        if cmd == "engine_stop":
            asyncio.create_task(self._stop_engine_async())
            return

        if cmd == "shutdown":
            if self._shutdown_ev is not None:
                self._shutdown_ev.set()
            return

    def cleanup_sync(self) -> None:
        if self._cleaned_up:
            return
        self._cleaned_up = True
        if self._auto_started and not self.args.keep_daemon and self._is_default_local:
            with contextlib.suppress(Exception):
                stop_engine(port=DEFAULT_PORT)

    async def run(self) -> int:
        # Redirect accidental stdout prints away from our JSON-line protocol pipe.
        sys.stdout = self._discard_buf
        self._loop = asyncio.get_running_loop()
        self._shutdown_ev = asyncio.Event()

        topo = discover_topology()
        if topo.e_core_cpus:
            with contextlib.suppress(Exception):
                pin_process_to_cpus(topo.e_core_cpus)

        with contextlib.suppress(Exception):
            await self.app.poll_server()
        self.emit({"type": "ready", "pid": os.getpid()})
        self.emit_state()

        if not self.args.no_auto_start and self._is_default_local and not self.app.status.online:
            asyncio.create_task(self._start_engine_async())

        # Dedicated reader thread keeps stdin non-blocking across all Python versions.
        loop = asyncio.get_running_loop()
        shutdown_ev = self._shutdown_ev

        def _stdin_reader() -> None:
            try:
                for raw in sys.stdin:
                    raw = raw.strip()
                    if not raw:
                        continue
                    try:
                        obj = json.loads(raw)
                    except ValueError:
                        continue
                    if isinstance(obj, dict):
                        asyncio.run_coroutine_threadsafe(self.handle_command(obj), loop)
            finally:
                loop.call_soon_threadsafe(shutdown_ev.set)

        reader = threading.Thread(target=_stdin_reader, daemon=True)
        reader.start()

        await shutdown_ev.wait()
        self._stop_active()
        if self._active_task is not None and not self._active_task.done():
            with contextlib.suppress(asyncio.CancelledError, asyncio.TimeoutError):
                await asyncio.wait_for(self._active_task, timeout=2.0)
        with contextlib.suppress(Exception):
            await self.app._cancel_prefix_warm()
        self.cleanup_sync()
        return 0


def build_backend_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="baymax-gui-backend")
    p.add_argument("--url", default=f"http://{DEFAULT_HOST}:{DEFAULT_PORT}")
    p.add_argument("--api-key", default="local")
    p.add_argument("--model", default=None)
    p.add_argument("--cwd", default=".")
    p.add_argument("--project", default=None)
    p.add_argument("--scratch", action="store_true")
    p.add_argument("--all-chat", action="store_true")
    p.add_argument("--thinking", default="auto")
    p.add_argument("--mode", choices=[m.value for m in PermissionMode], default=PermissionMode.AUTO_READ.value)
    p.add_argument("--profile", default=DEFAULT_PROFILE)
    p.add_argument("--no-auto-start", action="store_true")
    p.add_argument("--keep-daemon", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_backend_parser().parse_args(argv)
    backend = BaymaxGuiBackend(args)
    try:
        return asyncio.run(backend.run())
    finally:
        backend.cleanup_sync()


if __name__ == "__main__":
    raise SystemExit(main())
