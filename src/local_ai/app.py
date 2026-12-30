"""Direct-in-terminal Claude-Code-style REPL for Baymax ♥ (#FFC799 theme)."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import httpx
from pathlib import Path
from typing import Any, Awaitable, Callable

try:
    import termios
except ImportError:  # pragma: no cover - non-POSIX fallback
    termios = None  # type: ignore[assignment]

from prompt_toolkit import PromptSession
from prompt_toolkit.completion import Completer, Completion
from prompt_toolkit.history import InMemoryHistory
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.keys import Keys
from prompt_toolkit.patch_stdout import patch_stdout
from prompt_toolkit.styles import Style as PtStyle
from rich.console import Console
from rich.panel import Panel
from rich.rule import Rule
from rich.text import Text
from rich.theme import Theme

from .baymax_head import infer_turn_labels
from .client import (
    APP_THINKING_MODES,
    PLAN_MODES,
    BaymaxClient,
    ServerStatus,
    WorkflowStepTracker,
    _PURE_GREETING_RE,
    assess_turn_confidence,
    has_sufficient_web_evidence,
    is_action_build_request,
    is_autonomous_request,
    is_huge_project_request,
    is_planning_discussion_request,
    is_stale_cutoff_reply,
    recover_tool_calls_from_text,
    repair_tool_json_args,
    resolve_adaptive_temperature,
    resolve_gate_thinking,
    should_buffer_for_confidence,
    should_draft_plan,
    split_safe_stream_chunk,
)
from .formatting import TerminalMarkdownStream, normalize_markdown_reply
from .engine import (
    BAYMAX_ENGINE_DISPLAY,
    BAYMAX_MODEL_DISPLAY,
    DEFAULT_PROFILE,
    PROFILES,
    EnginePaths,
    ProfileName,
    engine_status_snapshot,
    resolve_profile,
    resolve_runtime,
    start_engine,
    stop_engine,
)
from .hardware import check_voice_capabilities, discover_topology, voice_record_and_transcribe
from .discipline import (
    GateSpec,
    PhaseGuard,
    TurnBandTracker,
    load_gates,
    run_goldfish_review,
    save_gates,
    verify_gates,
)
from .grounding import audit_claims, build_devils_advocate_prompt
from .harness import LoadGovernor, prune_stale_tool_outputs, sample_system_load
from .aci import build_error_receipt, format_error_receipt
from .headroom import compress_tool_output
from .workspaces import (
    WorkspaceState,
    create_scratch_workspace,
    detect_workspace_mode,
    list_projects,
    load_projects_root,
    open_project_workspace,
    save_projects_root,
    system_workspace,
)
from .intelligence import (
    build_repair_nudge,
    collect_diff_digest,
    refine_from_critique,
    run_adversarial_critic,
    run_best_of_two,
    run_isolated_worker,
)
from .jobs import BackgroundJob, JobManager, stream_subprocess
from .orchestrator import (
    SKILLS_DIR,
    ProjectPlan,
    _find_kdeconnect_device,
    draft_project_blueprint,
    extract_target_dir_from_goal,
    format_env_summary,
    format_plan_summary,
    is_heavy_gradle_compile,
    list_playbooks,
    load_matching_playbook,
    normalize_gradle_compile_cmd,
    probe_workspace_toolchain,
    run_project_build,
)
from .jarvis import (
    DEFAULT_JARVIS_TIER,
    JarvisTier,
    capture_screenshot,
    encode_image_data_url,
    jarvis_status_snapshot,
    start_jarvis_server,
    stop_jarvis_server,
)
from .memory import BAYMAX_SYSTEM_PROMPT, BaymaxMemoryStore, build_system_prompt, current_datetime_context
from .onboarding import BAYMAX_CREATOR_TAG, load_user_profile, run_onboarding_wizard
from .permissions import READ_ONLY_TOOLS, PermissionMode, ToolAccessPolicy
from .tools import (
    TOOL_GROUPS,
    TOOL_SCHEMAS,
    FileUndoStack,
    ToolResult,
    create_git_checkpoint,
    execute_tool,
    get_tool_schemas,
    list_git_checkpoints,
    preview_tool_call,
    restore_git_checkpoint,
)

ACCENT_HEX = "#FFC799"
THINKING_HEX = "#D8B498"
MUTED_HEX = "#8C8C98"
BRAND_NAME = "Baymax ♥"

SYSTEM_PROMPT = BAYMAX_SYSTEM_PROMPT

PERMISSION_BRIEFS: dict[PermissionMode, str] = {
    PermissionMode.ASK: "ask: confirms before every write, edit, web lookup, or command",
    PermissionMode.AUTO_READ: "auto-read: reads/searches freely; asks before edits or commands",
    PermissionMode.AUTO_EDIT: "auto-edit: reads and edits workspace freely; asks before commands",
    PermissionMode.YOLO: "yolo: runs all tools and commands without prompting",
}

SLASH_COMMAND_SPECS: tuple[tuple[str, str], ...] = (
    ("/auto", "ask once for the work, then run 6-stage FSM autonomously"),
    ("/build", "6-stage milestone planner + calibration (<goal>|resume|status)"),
    ("/resume-build", "resume latest interrupted build from saved plan.json"),
    ("/setup", "run interactive Baymax onboarding, model & speed estimator wizard"),
    ("/skills", "list or view on-demand domain playbooks (skills/*.md)"),
    ("/help", "show all slash commands and descriptions"),
    ("/chats", "browse or filter saved conversations"),
    ("/history", "alias for /chats"),
    ("/resume", "resume a saved chat by # or query"),
    ("/new", "start a fresh conversation session"),
    ("/init", "scan repo and generate BAYMAX.md project guide"),
    ("/memory", "inspect persisted facts and learned lessons"),
    ("/kb", "hybrid FTS5 + vector search or index workspace"),
    ("/map", "compact AST symbol map of files, classes, functions"),
    ("/sandbox", "toggle Bubblewrap OS sandbox (off|workspace|strict)"),
    ("/context", "inspect exact token breakdown vs context limit"),
    ("/btw", "cache-safe side question outside chat history"),
    ("/load", "inspect live host memory pressure and decode load"),
    ("/jobs", "monitor, tail, or cancel background jobs"),
    ("/gate-stats", "inspect Option B gate latency and speed stats"),
    ("/good", "log positive feedback note for Baymax"),
    ("/bad", "log corrective lesson for Baymax"),
    ("/checkpoint", "create, list, or restore git snapshots"),
    ("/deep", "adversarial critic refine or Best-of-2 judge"),
    ("/tdd", "reproduce -> patch -> run_checks repair loop"),
    ("/voice", "record voice prompt and transcribe via STT"),
    ("/compact", "smart summarize and compact context window"),
    ("/undo", "restore files modified by write/edit/multi_edit"),
    ("/plan", "workflow plan draft mode (auto|on|off)"),
    ("/screen", "capture Wayland screenshot and ask immediately"),
    ("/thinking", "reasoning effort (off|auto|smart-high|low|medium|high|xhigh)"),
    ("/mode", "tool approval policy (ask|auto-read|auto-edit|yolo)"),
    ("/profile", "inspect or switch engine profile (baymax|balanced|lean)"),
    ("/start", "start active inference backend"),
    ("/stop", "stop active inference backend"),
    ("/hardware", "CPU P/E core layout and AVX-VNNI status"),
    ("/status", "live server health, RSS, and CPU pins"),
    ("/tools", "toggle device tools or clear session rules"),
    ("/temp", "set sampling temperature (0.0-2.0|default)"),
    ("/project", "scratch / project / system-wide workspace modes"),
    ("/all", "switch to system-wide all-chat mode ($HOME)"),
    ("/gates", "manage and verify GATES.json acceptance checks"),
    ("/goldfish", "zero-context blind Goldfish diff review"),
    ("/cwd", "change tool working directory"),
    ("/copy", "copy last reply to clipboard (Ctrl+K)"),
    ("/think-view", "expand or collapse streamed <think> (Ctrl+O)"),
    ("/clear", "clear current conversation"),
    ("/quit", "exit UI and shut down engine"),
)
SLASH_COMMANDS: tuple[str, ...] = tuple(cmd for cmd, _ in SLASH_COMMAND_SPECS)
_SLASH_DESC_MAP: dict[str, str] = dict(SLASH_COMMAND_SPECS)


class SlashCommandCompleter(Completer):
    """Pop-up `/` command completer displaying brief descriptions live while typing."""

    def __init__(self, specs: tuple[tuple[str, str], ...] = SLASH_COMMAND_SPECS) -> None:
        self.specs = specs

    def get_completions(self, document: Any, complete_event: Any):
        text = str(document.text_before_cursor or "")
        if not text.startswith("/") or " " in text or "\n" in text:
            return
        needle = text.lower()
        sub_needle = needle[1:]
        prefix_hits = [(c, d) for c, d in self.specs if c.lower().startswith(needle)]
        sub_hits = (
            [(c, d) for c, d in self.specs if sub_needle in c.lower() and not c.lower().startswith(needle)]
            if sub_needle
            else []
        )
        for cmd, desc in (*prefix_hits, *sub_hits):
            yield Completion(cmd, start_position=-len(text), display=cmd, display_meta=desc)

DIVI_RICH_THEME = Theme(
    {
        "brand": f"bold {ACCENT_HEX}",
        "accent": ACCENT_HEX,
        "muted": MUTED_HEX,
        "think": f"italic {THINKING_HEX}",
        "ok": "bold #98C379",
        "warn": f"bold {ACCENT_HEX}",
        "err": "bold #E06C75",
    }
)

DIVI_PT_STYLE = PtStyle.from_dict(
    {
        "prompt": f"bold {ACCENT_HEX}",
        "prompt-heart": f"bold {ACCENT_HEX}",
        "prompt-arrow": f"bold {ACCENT_HEX}",
        "bottom-toolbar": "bg:#000000 #d0d0d8",
        "toolbar-brand": f"bold {ACCENT_HEX} bg:#000000",
        "toolbar-key": f"bold {ACCENT_HEX} bg:#000000",
        "toolbar-dim": "#8c8c98 bg:#000000",
        "toolbar-ok": "#98c379 bg:#000000",
        "toolbar-off": "#e06c75 bg:#000000",
        "completion-menu.completion": "bg:#0a0a0d #e6edf3",
        "completion-menu.completion.current": f"bg:{ACCENT_HEX} #000000 bold",
        "completion-menu.meta.completion": "bg:#0a0a0d #8c8c98",
        "completion-menu.meta.completion.current": f"bg:{ACCENT_HEX} #1a1a1f",
    }
)

ApprovalCallback = Callable[[str, dict[str, Any], str, str], Awaitable[tuple[str, str]]]

_FILE_STREAM_TOOLS = frozenset({"write_file", "edit_file", "multi_edit"})
_FILE_BODY_KEYS = frozenset({"content", "new_string", "old_string", "edits", "arguments", "text", "body", "code"})


def parse_mid_turn_mode_keys(data: bytes, buf: bytearray) -> int:
    """Consume raw terminal bytes and return the number of Shift+Tab presses (`\\x1b[Z` / `\\x1b[1;2Z`)."""
    if not data:
        return 0
    buf.extend(data)
    hits = 0
    while True:
        idx = buf.find(b"\x1b")
        if idx < 0:
            buf.clear()
            break
        if idx > 0:
            del buf[:idx]
        if buf.startswith(b"\x1b[Z"):
            hits += 1
            del buf[:3]
            continue
        if buf.startswith(b"\x1b[1;2Z"):
            hits += 1
            del buf[:6]
            continue
        # Wait for the rest of a partial escape sequence only while it could still match Shift+Tab.
        if b"\x1b[1;2Z".startswith(bytes(buf)) or b"\x1b[Z".startswith(bytes(buf)):
            break
        del buf[:1]
    if len(buf) > 16:
        del buf[:-16]
    return hits


class _LiveToolStreamRenderer:
    """Continuously render live file contents and tool arguments as tokens arrive."""

    def __init__(self, stream_out: Any, *, is_tty: bool, width: int, turn_t0: float) -> None:
        self.stream_out = stream_out
        self.is_tty = is_tty
        self.width = max(56, min(120, width))
        self.turn_t0 = turn_t0
        self.active = False
        self.cur_index: int | None = None
        self.calls: dict[int, dict[str, Any]] = {}
        self.streamed_file_tools: set[str] = set()
        self.status_line_active = False

    def has_streamed_body(self) -> bool:
        return any(bool(st.get("saw_body")) for st in self.calls.values())

    def _clear_partial(self) -> None:
        if self.status_line_active and self.is_tty:
            self.stream_out.write("\r\033[K")
            self.stream_out.flush()
            self.status_line_active = False

    def _clip(self, txt: str, limit: int) -> str:
        if len(txt) <= limit:
            return txt
        return txt[: max(12, limit - 3)] + "..."

    def _fmt_code_line(self, line_no: int, raw: str, arg_key: str) -> str:
        max_body = max(32, self.width - 14)
        body = self._clip(raw.expandtabs(4), max_body)
        if arg_key == "old_string":
            prefix = f"{line_no:>4} - "
            return f"\033[38;2;224;108;117m{prefix}{body}\033[0m" if self.is_tty else f"{prefix}{body}"
        if arg_key == "new_string":
            prefix = f"{line_no:>4} + "
            return f"\033[38;2;152;195;121m{prefix}{body}\033[0m" if self.is_tty else f"{prefix}{body}"
        prefix = f"{line_no:>4} │ "
        return f"\033[38;2;140;140;152m{prefix}\033[38;2;224;224;232m{body}\033[0m" if self.is_tty else f"{prefix}{body}"

    def _print_header(self, st: dict[str, Any]) -> None:
        name = st["name"]
        path = st["path"]
        if name in _FILE_STREAM_TOOLS:
            verb = "writing" if name == "write_file" else "editing"
            target = f"`{path}`" if path else name
            hdr = f"▸ {verb} {target}"
            line = f"\033[1;38;2;255;199;153m{hdr}\033[0m\n" if self.is_tty else f"{hdr}\n"
            self.stream_out.write(line)
            self.stream_out.flush()
            st["header_shown"] = True
            st["header_path"] = path

    def feed(self, ev: StreamEvent, *, now: float) -> bool:
        """Consume one `tool_delta` event; return True if it wrote output."""
        timings = ev.timings or {}
        usage = ev.usage or {}
        idx = int(timings.get("index") or 0)
        name = str(ev.text or "tool")
        state = str(timings.get("state") or "")
        path = str(timings.get("path") or "")
        arg_key = str(timings.get("arg_key") or "")
        chunk = str(timings.get("chunk") or "")
        chars = int(usage.get("chars") or 0)
        lines = int(usage.get("lines") or 0)

        # Early pulse when `<tool_call>` opens before `<function=name>` or JSON name arrives.
        if state == "preparing":
            self.active = True
            if not self.is_tty:
                return False
            el_s = now - self.turn_t0
            self.stream_out.write(
                f"\r\033[K\033[38;2;140;140;152m  ◇ preparing tool call... ({el_s:.1f}s · Ctrl+C to stop)\033[0m"
            )
            self.stream_out.flush()
            self.status_line_active = True
            return True

        # Backwards-compatible minimal tool_delta (e.g. legacy SSE delta.tool_calls without timings["state"]).
        if not state:
            if not self.is_tty:
                return False
            st = self.calls.setdefault(idx, {"name": name, "last_status_t": 0.0})
            if now - st["last_status_t"] >= 0.06:
                st["last_status_t"] = now
                el_s = now - self.turn_t0
                self.stream_out.write(
                    f"\r\033[K\033[38;2;140;140;152m  ◇ preparing tool `{name}` ({chars} chars · {el_s:.1f}s)...\033[0m"
                )
                self.stream_out.flush()
                self.status_line_active = True
                self.active = True
                return True
            return False

        st = self.calls.setdefault(
            idx,
            {
                "name": name,
                "path": path,
                "arg_key": "",
                "line_buf": "",
                "line_no": 1,
                "started_t": now,
                "last_status_t": 0.0,
                "header_shown": False,
                "header_path": "",
                "arg_preview": "",
                "chars": 0,
                "lines": 0,
                "saw_body": False,
                "finished": False,
            },
        )
        if name:
            st["name"] = name
        if path:
            st["path"] = path
        if chars:
            st["chars"] = chars
        if lines:
            st["lines"] = lines
        self.active = True
        self.cur_index = idx

        is_file_tool = st["name"] in _FILE_STREAM_TOOLS
        if is_file_tool:
            if not st["header_shown"]:
                self._clear_partial()
                self._print_header(st)
            elif path and path != st["header_path"] and not st["saw_body"]:
                self._clear_partial()
                note = f"  path: {path}\n"
                self.stream_out.write(f"\033[38;2;140;140;152m{note}\033[0m" if self.is_tty else note)
                self.stream_out.flush()
                st["header_path"] = path

            if arg_key and arg_key != st["arg_key"] and arg_key in _FILE_BODY_KEYS:
                if st["line_buf"]:
                    self._clear_partial()
                    self.stream_out.write(self._fmt_code_line(st["line_no"], st["line_buf"], st["arg_key"]) + "\n")
                    st["line_buf"] = ""
                    st["line_no"] += 1
                st["arg_key"] = arg_key
                st["line_no"] = 1
                if arg_key in ("old_string", "new_string", "edits"):
                    lbl = f"  ── {arg_key}\n"
                    self.stream_out.write(f"\033[38;2;140;140;152m{lbl}\033[0m" if self.is_tty else lbl)
                    self.stream_out.flush()

            if chunk and arg_key in _FILE_BODY_KEYS:
                st["saw_body"] = True
                self.streamed_file_tools.add(st["name"])
                if st["path"]:
                    self.streamed_file_tools.add(st["path"])
                norm = chunk.replace("\r\n", "\n").replace("\r", "\n")
                parts = (st["line_buf"] + norm).split("\n")
                complete, st["line_buf"] = parts[:-1], parts[-1]
                if complete:
                    self._clear_partial()
                    out_lines = [self._fmt_code_line(st["line_no"] + i, ln, st["arg_key"]) + "\n" for i, ln in enumerate(complete)]
                    st["line_no"] += len(complete)
                    self.stream_out.write("".join(out_lines))
                    self.stream_out.flush()
                    st["last_status_t"] = now
                if self.is_tty and st["line_buf"] and (now - st["last_status_t"] >= 0.035):
                    st["last_status_t"] = now
                    el_s = max(0.05, now - st["started_t"])
                    body_preview = self._fmt_code_line(st["line_no"], st["line_buf"], st["arg_key"])
                    stat = f"  [{st['chars']} ch · {el_s:.1f}s]"
                    self.stream_out.write(f"\r\033[K{body_preview}\033[38;2;140;140;152m{stat}\033[0m")
                    self.stream_out.flush()
                    self.status_line_active = True
            elif state == "start" and self.is_tty and not st["saw_body"]:
                el_s = now - self.turn_t0
                self.stream_out.write(f"\r\033[K\033[38;2;140;140;152m  │ preparing arguments ({el_s:.1f}s)...\033[0m")
                self.stream_out.flush()
                self.status_line_active = True

            if state == "ready" and not st["finished"]:
                self._clear_partial()
                if st["line_buf"]:
                    self.stream_out.write(self._fmt_code_line(st["line_no"], st["line_buf"], st["arg_key"]) + "\n")
                    st["line_buf"] = ""
                el_s = max(0.01, now - st["started_t"])
                n_lines = max(st["lines"], st["line_no"])
                footer = f"  └─ ready · {n_lines} line(s) · {st['chars']} chars · {el_s:.1f}s\n"
                self.stream_out.write(f"\033[38;2;140;140;152m{footer}\033[0m" if self.is_tty else footer)
                self.stream_out.flush()
                st["finished"] = True
            return True

        # Non-file tool call: show live streaming argument preview.
        if chunk:
            st["arg_preview"] = (st["arg_preview"] + " ".join(chunk.split()))[-120:]
        if state == "ready" and not st["finished"]:
            st["finished"] = True
            self._clear_partial()
            prev = self._clip(st["arg_preview"].strip(), max(24, self.width - 34))
            el_s = max(0.01, now - st["started_t"])
            msg = f"◇ {st['name']}" + (f" · `{prev}`" if prev else "") + f" ({st['chars']} chars · {el_s:.1f}s)\n"
            self.stream_out.write(f"\033[38;2;140;140;152m{msg}\033[0m" if self.is_tty else msg)
            self.stream_out.flush()
            return True
        if self.is_tty and (state == "start" or now - st["last_status_t"] >= 0.05):
            st["last_status_t"] = now
            el_s = now - self.turn_t0
            prev = self._clip(st["arg_preview"].strip(), max(24, self.width - 44))
            msg = f"  ◇ {st['name']}" + (f" · {prev}" if prev else "") + f" ({st['chars']} chars · {el_s:.1f}s)..."
            self.stream_out.write(f"\r\033[K\033[38;2;140;140;152m{msg}\033[0m")
            self.stream_out.flush()
            self.status_line_active = True
            return True
        return False

    def finish(self) -> None:
        self._clear_partial()
        for st in self.calls.values():
            if st.get("name") in _FILE_STREAM_TOOLS and st.get("line_buf") and not st.get("finished"):
                self.stream_out.write(self._fmt_code_line(st["line_no"], st["line_buf"], st["arg_key"]) + "\n")
                self.stream_out.flush()
                st["line_buf"] = ""
                st["finished"] = True
        self.active = False


def build_request_messages(
    cwd: Path,
    history: list[dict[str, Any]],
    *,
    tools_enabled: bool,
    memory_note: str = "",
    current_date: str | None = None,
) -> list[dict[str, Any]]:
    """Keep the byte-0 system+tools prefix directory-static for KV checkpoint hits."""
    msgs: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    today = current_date or current_datetime_context()
    ctx_bits = [f"today: {today}"]
    if tools_enabled:
        ctx_bits.insert(0, f"cwd: {cwd}")
    prefix_note = f"[{' | '.join(ctx_bits)}]" + (f"\n[memory: {memory_note}]" if memory_note else "")
    for i, msg in enumerate(history):
        if i == 0 and msg.get("role") == "user":
            cloned = dict(msg)
            raw_content = msg.get("content", "")
            if isinstance(raw_content, list):
                patched_parts: list[dict[str, Any]] = []
                injected = False
                for part in raw_content:
                    if not injected and isinstance(part, dict) and part.get("type") == "text":
                        p_copy = dict(part)
                        p_copy["text"] = f"{prefix_note}\n{part.get('text', '')}"
                        patched_parts.append(p_copy)
                        injected = True
                    else:
                        patched_parts.append(part)
                if not injected:
                    patched_parts.insert(0, {"type": "text", "text": prefix_note})
                cloned["content"] = patched_parts
            else:
                cloned["content"] = f"{prefix_note}\n{raw_content}"
            msgs.append(cloned)
        else:
            msgs.append(msg)
    return msgs


def compact_history(messages: list[dict[str, Any]], *, keep_last: int = 4) -> list[dict[str, Any]]:
    """Compact older conversation turns into a crisp summary while preserving recent turns."""
    if len(messages) <= keep_last:
        return list(messages)
    head = messages[:-keep_last]
    tail = messages[-keep_last:]
    notes: list[str] = []
    for m in head:
        role = str(m.get("role") or "")
        txt = m.get("content")
        if isinstance(txt, list):
            txt = " ".join(str(p.get("text", "")) for p in txt if isinstance(p, dict))
        snippet = " ".join(str(txt or "").split())[:220]
        if role in ("user", "assistant") and snippet:
            notes.append(f"- {role}: {snippet}")
    summary = "[Compacted earlier context]\n" + "\n".join(notes[-10:])
    return [{"role": "user", "content": summary}, *tail]


def offload_older_turns_to_nvme(
    messages: list[dict[str, Any]],
    store: BaymaxMemoryStore,
    *,
    keep_user_turns: int = 3,
) -> tuple[list[dict[str, Any]], int]:
    """Archive turns older than `keep_user_turns` onto NVMe (`kb.db`) so active RAM keeps only recent turns."""
    real_user_indices = [
        idx
        for idx, m in enumerate(messages)
        if m.get("role") == "user"
        and not (
            isinstance(m.get("content"), str)
            and (
                str(m.get("content")).startswith("[NVMe archived ")
                or str(m.get("content")).startswith("[Compacted earlier context]")
            )
        )
    ]
    if len(real_user_indices) <= keep_user_turns:
        return messages, 0

    cut_idx = real_user_indices[-keep_user_turns]
    head = messages[:cut_idx]
    tail = messages[cut_idx:]

    archived_pairs: list[tuple[str, str]] = []
    cur_u = ""
    cur_a: list[str] = []
    for m in head:
        role = str(m.get("role") or "")
        txt = m.get("content")
        if isinstance(txt, list):
            txt = " ".join(str(p.get("text", "")) for p in txt if isinstance(p, dict))
        clean = " ".join(str(txt or "").split())
        if not clean or clean.startswith("[NVMe archived ") or clean.startswith("[Compacted earlier context]"):
            continue
        if role == "user":
            if cur_u:
                archived_pairs.append((cur_u, " ".join(cur_a)))
            cur_u = clean
            cur_a = []
        elif role == "assistant":
            cur_a.append(clean)
    if cur_u:
        archived_pairs.append((cur_u, " ".join(cur_a)))

    if not archived_pairs:
        return messages, 0

    bullets: list[str] = []
    for u_txt, a_txt in archived_pairs:
        title = u_txt[:90]
        fix = a_txt[:700] if a_txt else "(no assistant text)"
        store.kb.upsert_episode(
            title=title,
            problem=u_txt[:400],
            fix=fix,
            tags=["nvme-offload", "chat-turn"],
        )
        bullets.append(f"- {u_txt[:90]}" + (f" -> {a_txt[:110]}" if a_txt else ""))

    recap = f"[NVMe archived {len(archived_pairs)} older turn(s) to kb.db — recall details via kb_search]\n" + "\n".join(bullets[-6:])
    return [{"role": "user", "content": recap}, *tail], len(archived_pairs)


def _copy_clipboard(text: str) -> str:
    for cmd in (["wl-copy"], ["xclip", "-selection", "clipboard"], ["xsel", "--clipboard", "--input"]):
        exe = shutil.which(cmd[0])
        if exe:
            try:
                subprocess.run([exe, *cmd[1:]], input=text, text=True, check=True, timeout=3)
                return f"Copied to clipboard via {cmd[0]}"
            except (OSError, subprocess.SubprocessError):
                pass
    return "Clipboard helper (wl-copy/xclip/xsel) not found"


def _format_diff_text(body: str) -> Text:
    txt = Text()
    for i, line in enumerate(body.splitlines()):
        if i:
            txt.append("\n")
        if line.startswith("+++") or line.startswith("---") or line.startswith("@@"):
            txt.append(line, style=f"bold {ACCENT_HEX}")
        elif line.startswith("+"):
            txt.append(line, style="#98C379")
        elif line.startswith("-"):
            txt.append(line, style="#E06C75")
        elif line.startswith("$ "):
            txt.append(line, style=f"bold {ACCENT_HEX}")
        else:
            txt.append(line, style="#d0d0d8")
    return txt


def _format_web_tool_preview(raw_output: str) -> Text | None:
    """Render structured web_search / web_research JSON cleanly for terminal display."""
    try:
        data = json.loads(raw_output)
    except ValueError:
        return None
    if not isinstance(data, dict):
        return None
    items = data.get("sources") if isinstance(data.get("sources"), list) else data.get("results")
    if not isinstance(items, list) or not items:
        return None
    out = Text()
    for idx, item in enumerate(items, 1):
        if idx > 1:
            out.append("\n")
        src = str(item.get("source") or "web")
        dom = str(item.get("domain") or "")
        pub = str(item.get("published_at") or item.get("date") or "")
        meta = " · ".join(p for p in (src, pub, dom, "cached" if item.get("cached") else "") if p)
        title = str(item.get("title") or item.get("url") or "Untitled")
        url = str(item.get("url") or "")
        excerpt = " ".join(str(item.get("excerpt") or item.get("snippet") or "").split())[:180]
        out.append(f"{idx}. {title} ", style=f"bold {ACCENT_HEX}")
        if meta:
            out.append(f"[{meta}]", style="muted")
        if url:
            out.append(f"\n   {url}", style="#98C379")
        if excerpt:
            out.append(f"\n   {excerpt}", style="#d0d0d8")
    return out


_BRIEFING_SKIP_DIRS = frozenset(
    {".git", ".venv", "venv", "node_modules", "__pycache__", ".pytest_cache", "models", "dist", "build", ".baymax"}
)
_BRIEFING_SUBDIRS = frozenset({"src", "tests", "app", "lib", "pkg", "cmd"})
_ABS_PATH_RE = re.compile(r"(?:^|[\s`'\"(,;:])((?:~|/)[A-Za-z0-9._~/-]+)")
_REL_PATH_RE = re.compile(r"(?:^|[\s`'\"(,;:])(\.{1,2}/[A-Za-z0-9._/-]+|[A-Za-z0-9._-]+/[A-Za-z0-9._/-]*)")


def _extract_prompt_directories(prompt: str, cwd: Path) -> list[Path]:
    """Extract up to 2 valid non-trivial directories explicitly mentioned in a user prompt."""
    if not prompt or "/" not in prompt:
        return []
    home_res = Path.home().resolve()
    root_res = Path("/").resolve()
    found: list[Path] = []
    seen: set[Path] = set()
    for pat in (_ABS_PATH_RE, _REL_PATH_RE):
        for match in pat.finditer(prompt):
            raw = match.group(1).rstrip(".,;:!?`'\" )]}")
            if not raw or raw.startswith(("http://", "https://", "//")):
                continue
            cand = Path(raw).expanduser()
            if not cand.is_absolute():
                cand = cwd / cand
            try:
                resolved = cand.resolve()
                if resolved in (root_res, home_res) or resolved in seen or not resolved.is_dir():
                    continue
            except OSError:
                continue
            seen.add(resolved)
            found.append(resolved)
            if len(found) >= 2:
                return found
    return found


def _build_folder_briefing(target: Path, kb: Any, *, query: str = "", max_chars: int = 1500) -> str:
    """Build a compact <50ms directory tree + manifest + AST repo_map briefing in Python."""
    try:
        entries = [
            e
            for e in target.iterdir()
            if e.name not in _BRIEFING_SKIP_DIRS
        ]
    except OSError as exc:
        return f"(unable to inspect directory: {exc})"
    if not entries:
        return "Directory is empty."

    dirs = sorted((e for e in entries if e.is_dir()), key=lambda p: p.name.lower())
    files = sorted((e for e in entries if not e.is_dir()), key=lambda p: p.name.lower())
    ordered = [f"{d.name}/" for d in dirs] + [f.name for f in files]
    top_preview = ", ".join(ordered[:24])
    if len(ordered) > 24:
        top_preview += f" (+{len(ordered) - 24} more)"
    sections: list[str] = [f"Top-level: {top_preview}"]

    subdir_lines: list[str] = []
    for d in dirs:
        if d.name.lower() in _BRIEFING_SUBDIRS:
            try:
                kids = sorted(
                    (f"{k.name}/" if k.is_dir() else k.name for k in d.iterdir() if k.name not in _BRIEFING_SKIP_DIRS),
                    key=lambda s: (not s.endswith("/"), s.lower()),
                )
            except OSError:
                continue
            if kids:
                kid_txt = ", ".join(kids[:10])
                if len(kids) > 10:
                    kid_txt += f" (+{len(kids) - 10} more)"
                subdir_lines.append(f"  {d.name}/: {kid_txt}")
    if subdir_lines:
        sections.append("Key subdirs:\n" + "\n".join(subdir_lines))

    for manifest_name in ("pyproject.toml", "package.json", "Cargo.toml", "README.md"):
        mp = target / manifest_name
        if mp.is_file():
            try:
                raw = mp.read_text(encoding="utf-8", errors="replace")
                compact = "\n".join(ln.rstrip() for ln in raw.splitlines() if ln.strip())[:320]
                if compact:
                    sections.append(f"{manifest_name}:\n{compact}")
                    break
            except OSError:
                continue

    if kb is not None:
        try:
            rm = kb.repo_map(target, query=query, max_files=8, max_chars=650, auto_index=False)
            map_txt = str(rm.get("map") or "").strip() if isinstance(rm, dict) else ""
            if int(rm.get("files_mapped") or 0) > 0 and map_txt:
                sections.append(f"AST repo_map:\n{map_txt}")
        except Exception:
            pass

    body = "\n".join(sections)
    if len(body) > max_chars:
        body = body[: max(0, max_chars - 3)].rstrip() + "..."
    return body


class BaymaxTerminalApp:
    """Direct-in-terminal Claude-Code-style interface for Baymax ♥."""

    def __init__(
        self,
        *,
        base_url: str = "http://127.0.0.1:8000",
        api_key: str = "local",
        model: str | None = None,
        cwd: Path | None = None,
        thinking: str = "auto",
        mode: PermissionMode = PermissionMode.AUTO_READ,
        profile: ProfileName = DEFAULT_PROFILE,
        engine_paths: EnginePaths | None = None,
        console: Console | None = None,
        approval_handler: ApprovalCallback | None = None,
        engine_kind: str = "baymax",
        jarvis_tier: JarvisTier = DEFAULT_JARVIS_TIER,
        initial_prompt: dict[str, Any] | None = None,
        memory_store: BaymaxMemoryStore | None = None,
        workspace_state: WorkspaceState | None = None,
        gui_emit: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self._gui_emit = gui_emit
        self._active_turn_task: asyncio.Task[None] | None = None
        self.client = BaymaxClient(base_url=base_url, api_key=api_key)
        self.cwd = (cwd or Path.cwd()).resolve()
        self.policy = ToolAccessPolicy(cwd=self.cwd, mode=mode)
        self.thinking_level = thinking if thinking in APP_THINKING_MODES else "auto"
        self.profile_name: ProfileName = resolve_profile(profile).name
        self.engine_paths = engine_paths or EnginePaths.discover()
        self.console = console or Console(theme=DIVI_RICH_THEME, highlight=False)
        self.approval_handler = approval_handler
        self.engine_kind = engine_kind
        self.jarvis_tier: JarvisTier = jarvis_tier
        self._initial_prompt = initial_prompt
        self.memory = memory_store or BaymaxMemoryStore()
        self.workspace: WorkspaceState = workspace_state or detect_workspace_mode(self.memory.root, self.cwd)
        self.cwd = self.workspace.path
        self.policy.set_cwd(self.cwd)
        self.brand_label = f"{BRAND_NAME} Kedo" if engine_kind == "jarvis" else BRAND_NAME

        self.show_thinking = True
        self.plan_mode: str = "auto"
        self.deep_mode: str = "off"
        self._one_shot_deep: bool = False
        self._one_shot_tdd: bool = False
        self._awaiting_auto_goal: bool = False
        self._auto_fsm_active: bool = False
        self.temperature: float | None = None
        self.configured_model = model
        self.status = ServerStatus(online=False)
        self.messages: list[dict[str, Any]] = []
        self.undo_stack = FileUndoStack()
        self.file_state: dict[Path, tuple[int, int]] = {}
        self.sandbox_mode: str = "off"
        self._last_band: TurnBandTracker | None = None
        self._pending_pre_turn_msg_len: int | None = None
        self._turn_tool_raw_by_id: dict[str, str] = {}
        self._turn_tool_sizes: list[dict[str, Any]] = []
        self.last_prompt_tokens: int = 0
        self.last_prompt_text: str = ""
        self.last_gate_lane: str = ""
        self.last_answer: str = ""
        self.last_reasoning: str = ""
        self.last_decode_tok_s: float | None = None
        self.last_ttft_s: float | None = None
        self.job_manager = JobManager()
        self._pending_job_notes: list[str] = []
        self.governor = LoadGovernor()
        self.unlocked_tool_groups: set[str] = set()
        self._warm_task: asyncio.Task[None] | None = None
        self._warmed_prefix_sig: str = ""
        self._session_prefix_note: str | None = None
        self._session_prefix_date: str | None = None
        self._session_prefix_cwd: str | None = None
        self._last_ctx_update_sig: str = ""
        self._turn_raw_outputs: dict[str, str] = {}
        self._turn_ccr_refs: list[str] = []
        self._should_exit = False
        self._prompt_history = InMemoryHistory()
        self._approval_session: PromptSession[str] | None = None
        self._tty_hotkey_state: tuple[int, Any, Any] | None = None
        self._tty_hotkey_paused: int = 0
        self._pending_approval_ctx: tuple[str, dict[str, Any]] | None = None

    def _reset_session_prefix(self) -> None:
        """Reset pinned `history[0]` context metadata only when conversation history resets."""
        self._session_prefix_note = None
        self._session_prefix_date = None
        self._session_prefix_cwd = None
        self._last_ctx_update_sig = ""

    def _active_model(self) -> str:
        return self.configured_model or self.status.model_id or BAYMAX_MODEL_DISPLAY

    async def poll_server(self) -> ServerStatus:
        self.status = await self.client.fetch_status()
        return self.status

    def cycle_thinking(self) -> str:
        idx = APP_THINKING_MODES.index(self.thinking_level)
        self.thinking_level = APP_THINKING_MODES[(idx + 1) % len(APP_THINKING_MODES)]
        return self.thinking_level

    def _context_usage_pct(self) -> int:
        max_ctx = self.status.max_tokens or resolve_profile(self.profile_name).ctx or 16384
        if self.last_prompt_tokens > 0 and self.messages:
            used = self.last_prompt_tokens
        else:
            chars = sum(len(json.dumps(m, default=str)) for m in self.messages)
            used = chars // 4 + (380 if self.messages else 0)
        return max(0, min(100, int(round(100.0 * used / max(1, max_ctx)))))

    def cycle_mode(self) -> PermissionMode:
        self.policy.mode = self.policy.mode.next_mode()
        return self.policy.mode

    def toggle_thinking_view(self) -> bool:
        self.show_thinking = not self.show_thinking
        return self.show_thinking

    def format_status_summary(self) -> str:
        model = self._active_model()
        state = self.status.state if self.status.online else "offline"
        rss = f"{self.status.rss_gb:.1f} GiB" if self.status.rss_gb else "?"
        if self.last_decode_tok_s is not None:
            spd = f"decode {self.last_decode_tok_s:.1f} tok/s (TTFT {self.last_ttft_s:.1f}s)"
        elif self.status.last_tok_s:
            spd = f"avg {self.status.last_tok_s:.1f} tok/s"
        else:
            spd = "-- tok/s"
        return (
            f"{BRAND_NAME} [{self.profile_name}] | {state} | {model} | "
            f"RAM {rss} | {spd} | think={self.thinking_level} | mode={self.policy.mode.value}"
        )

    def _bottom_toolbar_tokens(self) -> list[tuple[str, str]]:
        if self.status.online:
            state_style = "class:toolbar-ok"
            state_txt = f"{self.status.state}"
        else:
            state_style = "class:toolbar-off"
            state_txt = "offline"

        if self.last_decode_tok_s is not None:
            spd_txt = f"decode {self.last_decode_tok_s:.1f} tok/s"
        elif self.status.last_tok_s:
            spd_txt = f"avg {self.status.last_tok_s:.1f} tok/s"
        else:
            spd_txt = "-- tok/s"
        rss_txt = f"{self.status.rss_gb:.1f}G" if self.status.rss_gb else "?G"
        tools_txt = "ON" if self.policy.tools_enabled else "OFF"
        think_eye = "show" if self.show_thinking else "fold"
        ctx_pct = self._context_usage_pct()
        ctx_style = "class:toolbar-off" if ctx_pct >= 85 else ("class:toolbar-key" if ctx_pct >= 65 else "class:toolbar-dim")

        tier_tag = self.jarvis_tier if self.engine_kind == "jarvis" else f"{self.profile_name}·{self.workspace.label}"
        tokens: list[tuple[str, str]] = [
            ("class:toolbar-brand", f" {self.brand_label} "),
            ("class:toolbar-dim", f"[{tier_tag}] "),
            (state_style, state_txt),
            ("class:toolbar-dim", f" · {rss_txt} · {spd_txt} · "),
            (ctx_style, f"ctx:{ctx_pct}%"),
            ("class:toolbar-dim", " │ "),
            ("class:toolbar-key", f"think:{self.thinking_level}"),
            ("class:toolbar-dim", " (Ctrl+T) │ "),
            ("class:toolbar-key", f"plan:{self.plan_mode}"),
            ("class:toolbar-dim", " │ "),
            ("class:toolbar-key", f"mode:{self.policy.mode.value}"),
            ("class:toolbar-dim", " (Shift+Tab) │ "),
            ("class:toolbar-dim", f"tools:{tools_txt} │ <think>:{think_eye} (Ctrl+O) │ Ctrl+C stop "),
        ]
        active_jobs = self.job_manager.active_count()
        if active_jobs > 0:
            tokens.insert(5, ("class:toolbar-brand", f"jobs:{active_jobs} │ "))
        if self.deep_mode != "off":
            tokens.append(("class:toolbar-key", f"│ deep:{self.deep_mode} "))
        if self._auto_fsm_active or self._awaiting_auto_goal:
            tokens.append(("class:toolbar-brand", "│ auto:ON "))
        if self.undo_stack.entries:
            tokens.append(("class:toolbar-dim", f"│ undo:{len(self.undo_stack.entries)} "))
        return tokens

    def print_banner(self) -> None:
        body = Text()
        body.append(f"{BAYMAX_CREATOR_TAG}\n", style=f"bold {ACCENT_HEX}")
        if self.engine_kind == "jarvis":
            body.append("model: ", style=MUTED_HEX)
            body.append(f"{self._active_model()}", style="#e6edf3")
            body.append("  ·  tier: ", style=MUTED_HEX)
            body.append(f"{self.jarvis_tier}", style=f"bold {ACCENT_HEX}")
            body.append("  ·  engine: Baymax Sidekick\n", style=MUTED_HEX)
        else:
            prof = load_user_profile(self.memory.root)
            try:
                _, _, is_custom = resolve_runtime(self.engine_paths)
                native_tag = BAYMAX_ENGINE_DISPLAY if is_custom else f"{BAYMAX_ENGINE_DISPLAY} (fallback)"
            except FileNotFoundError:
                native_tag = f"{BAYMAX_ENGINE_DISPLAY} (not built yet — run /setup)"
            who = f"  ·  user: {prof.user_name}" if prof.user_name else ""
            ram_s = f"{prof.ram_total_gib:.0f} GiB" if prof.ram_total_gib > 0 else "auto"
            body.append("model: ", style=MUTED_HEX)
            body.append(f"{prof.model_id or BAYMAX_MODEL_DISPLAY}", style="#e6edf3")
            body.append("  ·  profile: ", style=MUTED_HEX)
            body.append(f"{self.profile_name}", style=f"bold {ACCENT_HEX}")
            body.append(f"  ·  engine: {native_tag}  ·  RAM: {ram_s}{who}\n", style=MUTED_HEX)
        body.append("cwd: ", style=MUTED_HEX)
        body.append(f"{self.cwd}  ", style="#d0d0d8")
        body.append(f"[{self.workspace.label}]\n", style=f"bold {ACCENT_HEX}")
        body.append(
            "Keys: Ctrl+C stop prompt · Ctrl+T thinking · Shift+Tab mode · Ctrl+O <think> · Ctrl+J/Alt+Enter newline · /undo · /chats · /help",
            style=MUTED_HEX,
        )
        self.console.print(Panel(body, border_style=ACCENT_HEX, padding=(0, 2)))

    def _emit_gui(self, event_type: str, **payload: Any) -> None:
        cb = getattr(self, "_gui_emit", None)
        if cb is not None:
            with contextlib.suppress(Exception):
                cb({"type": event_type, **payload})

    def _print_note(self, text: str, *, style: str = "muted") -> None:
        self.console.print(Text(text, style=style))
        self._emit_gui("note", text=text, style=style)

    def _cycle_mode_live(self) -> PermissionMode:
        """Switch permission mode immediately mid-turn and print a clear single-line notice."""
        mode = self.cycle_mode()
        stream_out = self.console.file
        if getattr(stream_out, "isatty", lambda: False)():
            with contextlib.suppress(OSError, ValueError):
                stream_out.write("\r\033[K")
                stream_out.flush()
        self._print_note(f"[{BRAND_NAME}] permission mode -> {mode.value}", style=ACCENT_HEX)
        return mode

    def _build_approval_key_bindings(self) -> KeyBindings:
        kb = KeyBindings()

        @kb.add("s-tab")
        def _bind_approval_mode(event: Any) -> None:
            self._cycle_mode_live()
            pending = self._pending_approval_ctx
            if pending is not None and self.policy.check(pending[0], pending[1]) == "allow":
                event.app.exit(result="__mode_allow__")
                return
            event.app.invalidate()

        return kb

    @contextlib.contextmanager
    def _pause_mid_turn_keys(self):
        """Temporarily restore normal cooked TTY settings while waiting on an interactive prompt."""
        self._tty_hotkey_paused += 1
        state = self._tty_hotkey_state
        if state is not None and termios is not None:
            fd, old_attrs, _cbreak_attrs = state
            with contextlib.suppress(OSError, termios.error):
                termios.tcsetattr(fd, termios.TCSADRAIN, old_attrs)
        try:
            yield
        finally:
            self._tty_hotkey_paused = max(0, self._tty_hotkey_paused - 1)
            if self._tty_hotkey_paused == 0 and self._tty_hotkey_state is not None and termios is not None:
                fd, _old_attrs, cbreak_attrs = self._tty_hotkey_state
                with contextlib.suppress(OSError, termios.error):
                    termios.tcsetattr(fd, termios.TCSADRAIN, cbreak_attrs)

    @contextlib.contextmanager
    def _mid_turn_key_listener(self, loop: asyncio.AbstractEventLoop):
        """Enable non-blocking Shift+Tab permission mode cycling throughout an active turn."""
        if termios is None or not getattr(sys.stdin, "isatty", lambda: False)():
            yield
            return
        try:
            fd = sys.stdin.fileno()
            old_attrs = termios.tcgetattr(fd)
        except (OSError, ValueError, termios.error):
            yield
            return
        cbreak_attrs = [
            old_attrs[0],
            old_attrs[1],
            old_attrs[2],
            old_attrs[3] & ~(termios.ICANON | termios.ECHO),
            old_attrs[4],
            old_attrs[5],
            list(old_attrs[6]),
        ]
        # Keep ISIG enabled so Ctrl+C continues to cancel the active turn immediately.
        cbreak_attrs[6][termios.VMIN] = 1
        cbreak_attrs[6][termios.VTIME] = 0
        esc_buf = bytearray()

        def _on_stdin_ready() -> None:
            if self._tty_hotkey_paused > 0:
                return
            try:
                chunk = os.read(fd, 64)
            except (OSError, BlockingIOError):
                return
            for _ in range(parse_mid_turn_mode_keys(chunk, esc_buf)):
                self._cycle_mode_live()

        installed = False
        try:
            termios.tcsetattr(fd, termios.TCSADRAIN, cbreak_attrs)
            self._tty_hotkey_state = (fd, old_attrs, cbreak_attrs)
            loop.add_reader(fd, _on_stdin_ready)
            installed = True
        except (OSError, ValueError, NotImplementedError, termios.error):
            self._tty_hotkey_state = None
            with contextlib.suppress(OSError, termios.error):
                termios.tcsetattr(fd, termios.TCSADRAIN, old_attrs)
        try:
            yield
        finally:
            if installed:
                with contextlib.suppress(OSError, ValueError, RuntimeError):
                    loop.remove_reader(fd)
            self._tty_hotkey_state = None
            self._tty_hotkey_paused = 0
            with contextlib.suppress(OSError, termios.error):
                termios.tcsetattr(fd, termios.TCSADRAIN, old_attrs)

    def _build_key_bindings(self) -> KeyBindings:
        kb = KeyBindings()

        @kb.add("c-t")
        def _bind_thinking(event: Any) -> None:
            level = self.cycle_thinking()
            self._print_note(f"[{BRAND_NAME}] thinking -> {level}", style=ACCENT_HEX)
            event.app.invalidate()

        @kb.add("s-tab")
        def _bind_mode(event: Any) -> None:
            mode = self.cycle_mode()
            self._print_note(f"[{BRAND_NAME}] permission mode -> {mode.value}", style=ACCENT_HEX)
            event.app.invalidate()

        @kb.add("c-o")
        def _bind_think_view(event: Any) -> None:
            vis = self.toggle_thinking_view()
            self._print_note(
                f"[{BRAND_NAME}] <think> display -> {'visible' if vis else 'collapsed'}",
                style=ACCENT_HEX,
            )
            event.app.invalidate()

        @kb.add("c-k")
        def _bind_copy(event: Any) -> None:
            if not self.last_answer:
                self._print_note(f"[{BRAND_NAME}] nothing generated yet to copy.")
            else:
                self._print_note(f"[{BRAND_NAME}] {_copy_clipboard(self.last_answer)}", style=ACCENT_HEX)
            event.app.invalidate()

        @kb.add("c-l")
        def _bind_clear(event: Any) -> None:
            self.console.clear()
            self.print_banner()
            event.app.invalidate()

        @kb.add(Keys.BracketedPaste)
        def _bind_paste(event: Any) -> None:
            pasted = event.data.replace("\r\n", "\n").replace("\r", "\n")
            event.current_buffer.insert_text(pasted)

        @kb.add("c-j")
        @kb.add("escape", "enter")
        def _bind_newline(event: Any) -> None:
            event.current_buffer.insert_text("\n")

        @kb.add("/")
        def _bind_slash_menu(event: Any) -> None:
            buf = event.current_buffer
            buf.insert_text("/")
            if buf.text == "/":
                buf.start_completion(select_first=False)

        @kb.add("c-q")
        def _bind_quit(event: Any) -> None:
            self._should_exit = True
            event.app.exit(result="/quit")

        return kb

    async def _warm_prefix_once(self) -> None:
        if self.engine_kind == "jarvis" or os.environ.get("BAYMAX_NO_WARM") == "1" or not self.status.online:
            return
        mem_note = self.memory.build_context_note(cwd=self.cwd)
        active_tools = get_tool_schemas(self.unlocked_tool_groups) if self.policy.tools_enabled else None
        sig = f"{self.cwd}|{self.policy.tools_enabled}|{current_datetime_context()}|{len(active_tools or ())}"
        if sig == self._warmed_prefix_sig:
            return
        warm_msgs = build_request_messages(
            self.cwd,
            [{"role": "user", "content": "ready"}],
            tools_enabled=self.policy.tools_enabled,
            memory_note=mem_note,
        )
        try:
            async with self.governor.inference_lock:
                ok = await self.client.warm_static_prefix(warm_msgs, model=self._active_model(), tools=active_tools)
            if ok:
                self._warmed_prefix_sig = sig
        except asyncio.CancelledError:
            raise
        except Exception:
            return

    def _schedule_prefix_warm(self) -> None:
        if self.engine_kind == "jarvis" or os.environ.get("BAYMAX_NO_WARM") == "1" or not self.status.online:
            return
        if self._warm_task is not None and not self._warm_task.done():
            return
        self._warm_task = asyncio.create_task(self._warm_prefix_once())

    async def _cancel_prefix_warm(self) -> None:
        task = self._warm_task
        if task is None or task.done():
            return
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await task

    @contextlib.asynccontextmanager
    async def _live_status_ticker(self, label: str):
        """Show an immediate TTY status line with live elapsed seconds and Ctrl+C hint."""
        if self._gui_emit is not None:
            self._emit_gui("status", text=label)
            try:
                yield
            finally:
                self._emit_gui("status", text="")
            return
        stream_out = self.console.file
        is_tty = bool(getattr(stream_out, "isatty", lambda: False)())
        if not is_tty:
            yield
            return
        t0 = time.perf_counter()
        stream_out.write(f"\033[38;2;140;140;152m◇ {label}... (Ctrl+C to stop)\033[0m")
        stream_out.flush()

        async def _tick() -> None:
            while True:
                await asyncio.sleep(0.5)
                el_s = time.perf_counter() - t0
                stream_out.write(f"\r\033[K\033[38;2;140;140;152m◇ {label}... ({el_s:.0f}s · Ctrl+C to stop)\033[0m")
                stream_out.flush()

        tick_task = asyncio.create_task(_tick())
        try:
            yield
        finally:
            tick_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await tick_task
            stream_out.write("\r\033[K")
            stream_out.flush()

    async def run(self) -> None:
        """Run the interactive direct-in-terminal prompt loop."""
        await self.poll_server()
        self.print_banner()
        if self._initial_prompt is None:
            self._schedule_prefix_warm()

        session: PromptSession[str] = PromptSession(
            history=self._prompt_history,
            completer=SlashCommandCompleter(SLASH_COMMAND_SPECS),
            complete_while_typing=True,
            reserve_space_for_menu=10,
            key_bindings=self._build_key_bindings(),
            bottom_toolbar=self._bottom_toolbar_tokens,
            style=DIVI_PT_STYLE,
        )
        self._approval_session = PromptSession(
            key_bindings=self._build_approval_key_bindings(),
            style=DIVI_PT_STYLE,
        )

        if self._initial_prompt is not None:
            init_msg = self._initial_prompt
            self._initial_prompt = None
            pre_len = len(self.messages)
            self.messages.append(init_msg)
            if isinstance(init_msg.get("content"), str):
                self.memory.log_message("user", init_msg["content"])
            await self._run_cancellable_turn(pre_turn_msg_len=pre_len)

        try:
            with patch_stdout(raw=True):
                while not self._should_exit:
                    try:
                        raw = await session.prompt_async(
                            [
                                ("class:prompt", f"{self.brand_label} "),
                                ("class:prompt-arrow", "❯ "),
                            ]
                        )
                    except EOFError:
                        break
                    except KeyboardInterrupt:
                        self._print_note(f"[{BRAND_NAME}] type /quit or Ctrl+D to exit.", style=MUTED_HEX)
                        continue

                    if self._should_exit:
                        break

                    await self.handle_user_input(raw)
        finally:
            await self.job_manager.shutdown_all()

    async def handle_user_input(self, raw: str) -> None:
        """Handle a single submitted prompt line or `/slash` command."""
        text = raw.strip()
        if not text:
            return
        if text == "/":
            self._awaiting_auto_goal = False
            await self.handle_slash("/help")
            return
        if text.startswith("/"):
            if text.lower() not in ("/auto",):
                self._awaiting_auto_goal = False
            await self.handle_slash(text)
            return
        if self._awaiting_auto_goal:
            self._awaiting_auto_goal = False
            await self._run_autonomous_fsm(text)
            return

        if self._pending_job_notes:
            notes = "\n".join(self._pending_job_notes)
            self._pending_job_notes.clear()
            text = f"{notes}\n\n{text}"

        self.console.print(Rule(style="#2d2d35"))
        pre_len = len(self.messages)
        self.messages.append({"role": "user", "content": text})
        self.memory.log_message("user", text)
        await self._run_cancellable_turn(pre_turn_msg_len=pre_len)

    def _sanitize_cancelled_history(self, pre_turn_msg_len: int | None) -> int:
        """Preserve completed tool actions on Ctrl+C (keeping KV cache & memory) or roll back if none ran."""
        def _drop_incomplete_tool_batches(start_idx: int) -> None:
            while len(self.messages) > start_idx:
                asst_i = -1
                for i in range(len(self.messages) - 1, start_idx - 1, -1):
                    m = self.messages[i]
                    if m.get("role") == "assistant" and m.get("tool_calls"):
                        asst_i = i
                        break
                if asst_i < 0:
                    break
                expected_ids = {
                    str(tc.get("id") or "")
                    for tc in (self.messages[asst_i].get("tool_calls") or [])
                    if isinstance(tc, dict) and tc.get("id")
                }
                answered_ids = {
                    str(m.get("tool_call_id") or "")
                    for m in self.messages[asst_i + 1 :]
                    if m.get("role") == "tool" and m.get("tool_call_id")
                }
                if expected_ids and not expected_ids.issubset(answered_ids):
                    del self.messages[asst_i:]
                    continue
                break

        base_idx = 0
        if pre_turn_msg_len is not None:
            base_idx = max(0, min(pre_turn_msg_len, len(self.messages)))
            turn_slice = self.messages[base_idx:]
            last_tool_rel = max((i for i, m in enumerate(turn_slice) if m.get("role") == "tool"), default=-1)
            if last_tool_rel < 0:
                if pre_turn_msg_len <= len(self.messages):
                    del self.messages[base_idx:]
                    return 0
                _drop_incomplete_tool_batches(0)
                return 0
            keep_end = base_idx + last_tool_rel + 1
            del self.messages[keep_end:]
            _drop_incomplete_tool_batches(base_idx)
            kept_tools = sum(1 for m in self.messages[base_idx:] if m.get("role") == "tool")
            if kept_tools > 0:
                self.messages.append(
                    {
                        "role": "assistant",
                        "content": "[stopped by user after the completed tool actions above]",
                    }
                )
            elif pre_turn_msg_len <= len(self.messages):
                del self.messages[base_idx:]
            return kept_tools

        _drop_incomplete_tool_batches(0)
        return 0

    async def _run_cancellable_turn(self, *, pre_turn_msg_len: int | None = None) -> None:
        """Run one agent turn with safe Ctrl+C prompt cancellation (engine stays online)."""
        if pre_turn_msg_len is None:
            pre_turn_msg_len = getattr(self, "_pending_pre_turn_msg_len", None)
        self._pending_pre_turn_msg_len = None
        loop = asyncio.get_running_loop()
        turn_task = asyncio.create_task(self.run_agent_turn())
        self._active_turn_task = turn_task
        self._emit_gui("turn_started")
        sigint_installed = False
        cancel_requested = False

        def _on_sigint() -> None:
            nonlocal cancel_requested
            if not cancel_requested and not turn_task.done():
                cancel_requested = True
                turn_task.cancel()

        def _reset_tty() -> None:
            stream_out = self.console.file
            if getattr(stream_out, "isatty", lambda: False)():
                with contextlib.suppress(OSError, ValueError):
                    stream_out.write("\r\033[K\033[0m\n")
                    stream_out.flush()

        cancelled = False
        try:
            try:
                loop.add_signal_handler(signal.SIGINT, _on_sigint)
                sigint_installed = True
            except (NotImplementedError, RuntimeError, ValueError):
                pass
            with self._mid_turn_key_listener(loop):
                await turn_task
        except asyncio.CancelledError:
            cancelled = True
            if not turn_task.done():
                turn_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await turn_task
        except (httpx.ConnectError, httpx.ConnectTimeout, ConnectionError):
            _reset_tty()
            self._sanitize_cancelled_history(pre_turn_msg_len)
            base_url = getattr(self.client, "base_url", "http://127.0.0.1:8000")
            self.console.print(
                Panel(
                    Text(
                        f"Cannot reach the local Baymax engine at {base_url}.\n"
                        "It looks offline or the model has not been downloaded yet.\n\n"
                        "Fix:\n"
                        "  1. Run `baymax start` to start the local engine.\n"
                        "  2. If no model is installed yet, run `baymax setup` and press `y` to download.",
                    ),
                    title="Engine offline",
                    border_style="#f7768e",
                )
            )
            return
        except KeyboardInterrupt:
            cancelled = True
            turn_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await turn_task
        finally:
            if sigint_installed:
                with contextlib.suppress(NotImplementedError, RuntimeError, ValueError):
                    loop.remove_signal_handler(signal.SIGINT)
            self._active_turn_task = None
            kept_tools = 0
            if cancelled:
                _reset_tty()
                kept_tools = self._sanitize_cancelled_history(pre_turn_msg_len)
            await self.poll_server()
            if cancelled:
                kept_note = (
                    f" — kept {kept_tools} completed tool result(s) in context"
                    if kept_tools > 0
                    else ""
                )
                if self.status.online:
                    self._print_note(
                        f"[{BRAND_NAME}] stopped current prompt{kept_note} (engine still online — ready for next prompt).",
                        style="warn",
                    )
                else:
                    self._print_note(
                        f"[{BRAND_NAME}] stopped current prompt{kept_note} (engine offline — run /start if needed).",
                        style="warn",
                    )
            self._emit_gui("turn_cancelled" if cancelled else "turn_done", kept_tools=kept_tools)

    async def handle_slash(self, raw: str) -> None:
        """Execute a `/` control command."""
        parts = raw.split(maxsplit=1)
        cmd = parts[0].lower()
        arg = parts[1].strip() if len(parts) > 1 else ""

        if cmd in ("/quit", "/exit"):
            self._should_exit = True
            self._print_note(f"[{BRAND_NAME}] exiting and releasing RAM...", style=ACCENT_HEX)
            return

        if cmd == "/help":
            help_txt = Text()
            for c_name, c_desc in SLASH_COMMAND_SPECS:
                help_txt.append(f"  {c_name:<18}", style=f"bold {ACCENT_HEX}")
                help_txt.append(f"{c_desc}\n", style="#d0d0d8")
            help_txt.append("\n  Tip: type `/` alone in the prompt for the live interactive menu.\n", style=MUTED_HEX)
            self.console.print(Panel(help_txt, title=f"{self.brand_label} Commands", border_style=ACCENT_HEX))
            return

        if cmd == "/resume-build":
            await self.handle_slash(f"/build resume {arg}".strip())
            return

        if cmd == "/setup":
            prof = await asyncio.to_thread(run_onboarding_wizard, self.memory.root, console=self.console)
            self.profile_name = prof.ram_profile or self.profile_name
            try:
                self.policy.mode = PermissionMode(prof.permission_mode)
            except ValueError:
                pass
            if prof.api_base_url:
                self.client.base_url = prof.api_base_url.rstrip("/")
            if hasattr(self, "system_prompt"):
                self.system_prompt = build_system_prompt(prof)
            return

        if cmd == "/skills":
            playbooks = list_playbooks(SKILLS_DIR)
            if not arg:
                if not playbooks:
                    self._print_note("No playbooks found under `skills/`.", style="muted")
                    return
                txt = Text()
                for pb in playbooks:
                    txt.append(f"  {pb['name']:<14}", style=f"bold {ACCENT_HEX}")
                    txt.append(f"{pb['title']}\n", style="#d0d0d8")
                txt.append("\n  Run `/skills <name>` to preview a playbook. Baymax reads them only when needed.\n", style=MUTED_HEX)
                self.console.print(Panel(txt, title="On-Demand Playbooks (skills/)", border_style=ACCENT_HEX))
                return
            name = arg.strip().lower().removesuffix(".md")
            target = (SKILLS_DIR / f"{name}.md").resolve()
            if not target.is_file() or target.parent != SKILLS_DIR:
                self._print_note(f"Unknown playbook `{arg}`. Run `/skills` to list available playbooks.", style="warn")
                return
            self.console.print(
                Panel(
                    Text(target.read_text(encoding="utf-8", errors="replace")),
                    title=f"Playbook: skills/{name}.md",
                    border_style=ACCENT_HEX,
                )
            )
            return

        if cmd == "/auto":
            sub = arg.lower()
            if sub in ("cancel", "off", "stop"):
                self._awaiting_auto_goal = False
                self._print_note(f"[{BRAND_NAME}] autonomous mode cancelled.", style="muted")
                return
            if sub == "status":
                await self.handle_slash("/build status")
                return
            if sub == "resume" or sub.startswith("resume "):
                await self.handle_slash(f"/build {arg}")
                return
            if not arg:
                self._awaiting_auto_goal = True
                self.console.print(
                    Panel(
                        Text(
                            "What's the work? (Describe what to build or do — I'll probe your machine, "
                            "plan milestones, install missing tools locally, write & verify everything on my own.)\n"
                            "Type `/auto cancel` to exit.",
                            style="#d0d0d8",
                        ),
                        title=f"{self.brand_label} · Autonomous Mode",
                        border_style=ACCENT_HEX,
                    )
                )
                return
            await self._run_autonomous_fsm(arg)
            return

        if cmd in ("/chats", "/history"):
            convs = self.memory.list_conversations(limit=30)
            if arg:
                q_low = arg.lower()
                convs = [c for c in convs if q_low in c["title"].lower() or q_low in c["session_id"].lower()]
            if not convs:
                self._print_note("No matching saved conversations yet.", style="muted")
                return
            body = Text()
            for idx, conv in enumerate(convs[:20], 1):
                mark = "*" if conv["session_id"] == self.memory.session_id else " "
                body.append(f"{mark}{idx:>2}. ", style=f"bold {ACCENT_HEX}")
                body.append(f"{conv['updated_at']}  ", style="muted")
                body.append(f"({conv['turns']:>2} msgs)  ", style="muted")
                body.append(f"{conv['title']}\n", style="#e6edf3")
            body.append("\nUse `/resume <#>` or `/resume <keyword>` to continue one.", style="muted")
            self.console.print(Panel(body, title="Saved Conversations", border_style=ACCENT_HEX))
            return

        if cmd == "/resume":
            convs = self.memory.list_conversations(limit=50)
            if not convs:
                self._print_note("No saved conversations to resume.", style="warn")
                return
            target_id = ""
            if not arg:
                target_id = convs[0]["session_id"]
            elif arg.isdigit():
                idx = int(arg) - 1
                if 0 <= idx < len(convs):
                    target_id = convs[idx]["session_id"]
            else:
                q_low = arg.lower()
                match = next(
                    (
                        c["session_id"]
                        for c in convs
                        if c["session_id"] == arg or c["session_id"].startswith(arg) or q_low in c["title"].lower()
                    ),
                    "",
                )
                target_id = match or arg
            loaded = self.memory.load_conversation(target_id) if target_id else []
            if not loaded:
                self._print_note(f"Conversation `{arg}` not found. Try /chats.", style="warn")
                return
            self.messages = list(loaded)
            self._reset_session_prefix()
            self.last_prompt_tokens = 0
            last_asst = next((m["content"] for m in reversed(loaded) if m["role"] == "assistant"), "")
            self.last_answer = last_asst
            self.last_reasoning = ""
            self._print_note(f"[{BRAND_NAME}] resumed `{target_id}` ({len(loaded)} messages).", style=ACCENT_HEX)
            preview = Text()
            for m in loaded[-4:]:
                who = (load_user_profile(self.memory.root).user_name or "You") if m["role"] == "user" else BRAND_NAME
                who_style = f"bold {ACCENT_HEX}" if m["role"] == "assistant" else "#98C379"
                snippet = " ".join(m["content"].split())
                if len(snippet) > 140:
                    snippet = snippet[:137].rstrip() + "..."
                preview.append(f"{who}: ", style=who_style)
                preview.append(f"{snippet}\n", style="#d0d0d8")
            self.console.print(Panel(preview, title="Recent Context", border_style="#3d332b"))
            return

        if cmd == "/new":
            self.messages.clear()
            self._reset_session_prefix()
            self.file_state.clear()
            self.memory.start_new_session()
            self.last_answer = ""
            self.last_reasoning = ""
            self.last_prompt_tokens = 0
            self.last_decode_tok_s = None
            self.last_ttft_s = None
            self._print_note(f"[{BRAND_NAME}] started a new conversation.", style=ACCENT_HEX)
            return

        if cmd == "/init":
            guide_path = self.cwd / "BAYMAX.md"
            detected_cmds: list[str] = []
            if (self.cwd / ".venv" / "bin" / "pytest").is_file():
                detected_cmds.append(".venv/bin/pytest -v")
            elif (self.cwd / "tests").is_dir():
                detected_cmds.append("pytest -v")
            if (self.cwd / "colibri" / "c" / "tools" / "check_env_registry.py").is_file():
                detected_cmds.append("python3 colibri/c/tools/check_env_registry.py")
            if (self.cwd / "Cargo.toml").is_file():
                detected_cmds.append("cargo test")
            if (self.cwd / "package.json").is_file():
                detected_cmds.append("npm test")
            top_entries = sorted(
                p.name + ("/" if p.is_dir() else "")
                for p in self.cwd.iterdir()
                if not p.name.startswith(".") and p.name not in ("node_modules", "__pycache__", "models")
            )[:18]
            body = "\n".join(
                [
                    f"# BAYMAX.md — {self.cwd.name}",
                    "",
                    "## Project Layout",
                    "- Top entries: " + (", ".join(f"`{e}`" for e in top_entries) or "(empty)"),
                    "",
                    "## Verification Commands",
                    *([f"- `{c}`" for c in detected_cmds] or ["- Add test/build commands here."]),
                    "",
                    "## Coding & Tool Rules",
                    "- Always read a file with `read_file` before `edit_file`/`multi_edit`.",
                    "- Never leave `TODO`, `pass` stubs, or unverified edits; run `run_checks` after changes.",
                ]
            )
            guide_path.write_text(body + "\n", encoding="utf-8")
            self._print_note(f"[{BRAND_NAME}] generated `{guide_path}` ({len(top_entries)} entries scanned).", style="ok")
            return

        if cmd == "/sandbox":
            valid = ("off", "workspace", "strict")
            chosen = arg.strip().lower()
            if not chosen:
                bwrap_ok = bool(shutil.which("bwrap"))
                self._print_note(
                    f"[Sandbox] mode={self.sandbox_mode} | bwrap={'installed' if bwrap_ok else 'missing'} | options: off, workspace, strict",
                    style=ACCENT_HEX,
                )
                return
            if chosen not in valid:
                self._print_note(f"Valid sandbox modes: {', '.join(valid)}", style="err")
                return
            self.sandbox_mode = chosen
            self._print_note(f"[{BRAND_NAME}] sandbox -> {chosen}", style="ok")
            return

        if cmd == "/context":
            prof_ctx = PROFILES[self.profile_name].ctx
            sys_chars = len(SYSTEM_PROMPT)
            tools_chars = len(json.dumps(TOOL_SCHEMAS)) if self.policy.tools_enabled else 0
            mem_chars = len(self.memory.build_context_note(cwd=self.cwd))
            tool_hist_chars = sum(len(json.dumps(m, default=str)) for m in self.messages if m.get("role") == "tool")
            chat_chars = sum(len(json.dumps(m, default=str)) for m in self.messages if m.get("role") != "tool")
            est_tok = (sys_chars + tools_chars + mem_chars + tool_hist_chars + chat_chars) // 4
            grid = {
                "ctx_limit_tokens": prof_ctx,
                "estimated_total_tokens": est_tok,
                "usage_pct": round(100.0 * est_tok / max(1, prof_ctx), 1),
                "breakdown_tokens_est": {
                    "system": sys_chars // 4,
                    "tools": tools_chars // 4,
                    "memory_and_BAYMAX_md": mem_chars // 4,
                    "dialogue": chat_chars // 4,
                    "tool_outputs": tool_hist_chars // 4,
                },
                "read_files_tracked": len(self.file_state),
                "last_reported_prompt_tokens": self.last_prompt_tokens or None,
            }
            self.console.print(Panel(Text(json.dumps(grid, indent=2)), title="Context Window Usage", border_style=ACCENT_HEX))
            return

        if cmd == "/btw":
            q = arg.strip()
            if not q:
                self._print_note("Usage: `/btw <side question>` (answers cleanly without modifying chat history).", style="warn")
                return
            if not self.status.online:
                await self.poll_server()
            if not self.status.online:
                self._print_note(f"[{BRAND_NAME}] engine offline — run `/start` first.", style="warn")
                return
            btw_msgs = [
                *build_request_messages(
                    self.cwd,
                    self.messages[-6:],
                    tools_enabled=False,
                    memory_note=self.memory.build_context_note(cwd=self.cwd),
                ),
                {"role": "user", "content": f"[Side question — answer concisely and directly without modifying files:]\n{q}"},
            ]
            chunks: list[str] = []
            async with self.governor.inference_lock:
                async with contextlib.aclosing(
                    self.client.stream_chat(
                        model=self._active_model(),
                        messages=btw_msgs,
                        thinking_level="off",
                        tools=None,
                        max_tokens=450,
                    )
                ) as st:
                    async for ev in st:
                        if ev.kind == "content":
                            chunks.append(ev.text)
            ans = normalize_markdown_reply("".join(chunks).strip()) or "(no output)"
            self.console.print(Panel(Text(ans), title=f"BTW · {q[:48]}", border_style=ACCENT_HEX))
            return

        if cmd == "/memory":
            recalled = self.memory.recall(arg)
            self.console.print(
                Panel(
                    Text(json.dumps(recalled, indent=2, ensure_ascii=False) or "(empty)"),
                    title=f"Memory ({self.memory.root})",
                    border_style=ACCENT_HEX,
                )
            )
            return

        if cmd == "/kb":
            if arg.lower() == "index" or arg.lower().startswith("index "):
                raw_target = arg[5:].strip()
                target = Path(raw_target).expanduser().resolve() if raw_target else self.cwd
                res = await asyncio.to_thread(self.memory.kb.index_path, target)
                self._print_note(
                    f"[KB] {res.get('target')}: indexed={res.get('indexed', 0)}, cached={res.get('skipped', 0)}, "
                    f"chunks={res.get('total_chunks', 0)} ({res.get('db_mb', 0.0)} MB, {res.get('elapsed_ms', 0.0)} ms)",
                    style="ok" if res.get("ok") else "err",
                )
                return
            if not arg:
                st = await asyncio.to_thread(self.memory.kb.stats)
                self._print_note(
                    f"[KB] {self.memory.kb.db_path}: {st['documents']} docs, {st['chunks']} chunks, "
                    f"{st['episodes']} episodes ({st['db_mb']} MB). Use `/kb index` or `/kb <query>`.",
                    style=ACCENT_HEX,
                )
                return
            hits = await asyncio.to_thread(self.memory.kb.search, arg, limit=5)
            self.console.print(
                Panel(
                    Text(json.dumps(hits, indent=2, ensure_ascii=False) or "(no matches)"),
                    title=f"KB Search: {arg}",
                    border_style=ACCENT_HEX,
                )
            )
            return

        if cmd == "/map":
            sym_map = await asyncio.to_thread(self.memory.kb.repo_map, self.cwd, query=arg.strip())
            map_text = str(sym_map.get("map") or "") if isinstance(sym_map, dict) else str(sym_map or "")
            self.console.print(
                Panel(
                    Text(map_text or "(no symbols indexed — run `/kb index`)"),
                    title=f"Repo AST Map{f': {arg.strip()}' if arg.strip() else ''}",
                    border_style=ACCENT_HEX,
                )
            )
            return

        if cmd == "/jobs":
            sub = arg.split()
            act = sub[0].lower() if sub else "list"
            if act == "popup":
                choice = (sub[1].lower() if len(sub) > 1 else "").strip()
                if choice in ("on", "off"):
                    self.job_manager.notifier.enabled = choice == "on"
                    self._print_note(f"[{BRAND_NAME}] desktop popups -> {choice}", style="ok")
                else:
                    st = "on" if self.job_manager.notifier.enabled else "off"
                    self._print_note(f"[{BRAND_NAME}] desktop popups are {st} (`/jobs popup on|off`)", style=ACCENT_HEX)
                return
            if act == "cancel" and len(sub) > 1:
                ok = await self.job_manager.cancel_job(sub[1])
                self._print_note(
                    f"[{BRAND_NAME}] cancelled {sub[1]}" if ok else f"[{BRAND_NAME}] job {sub[1]} is not running",
                    style="ok" if ok else "warn",
                )
                return
            if act == "tail":
                jid = sub[1] if len(sub) > 1 else ""
                info = self.job_manager.tail_job(jid, lines=30)
                if info is None:
                    self._print_note(f"[{BRAND_NAME}] no matching job found.", style="muted")
                    return
                body = "\n".join(info.get("lines") or []) or "(no output yet)"
                self.console.print(
                    Panel(Text(body), title=f"{info['id']} [{info['status']} · {info['elapsed_s']}s] {info['title']}", border_style=ACCENT_HEX)
                )
                return
            jobs = self.job_manager.list_jobs()
            if not jobs:
                self._print_note(f"[{BRAND_NAME}] no background jobs recorded yet.", style="muted")
                return
            self.console.print(
                Panel(
                    Text(json.dumps(jobs, indent=2, ensure_ascii=False)),
                    title=f"Background Jobs ({self.job_manager.active_count()} running)",
                    border_style=ACCENT_HEX,
                )
            )
            return

        if cmd == "/gate-stats":
            st = self.memory.gate_stats()
            self.console.print(
                Panel(
                    Text(json.dumps(st, indent=2, ensure_ascii=False)),
                    title="Option B Gate Telemetry",
                    border_style=ACCENT_HEX,
                )
            )
            return

        if cmd in ("/good", "/bad"):
            positive = cmd == "/good"
            correction = arg.strip()
            if not positive and not correction and self._approval_session is not None and getattr(self.console.file, "isatty", lambda: False)():
                try:
                    entered = await self._approval_session.prompt_async("What should Baymax have done instead? (Enter to skip): ")
                    correction = entered.strip()
                except (EOFError, KeyboardInterrupt):
                    correction = ""
            target_prompt = self.last_prompt_text or next(
                (str(m.get("content") or "") for m in reversed(self.messages) if m.get("role") == "user" and isinstance(m.get("content"), str)),
                "",
            )
            res = self.memory.record_user_feedback(
                prompt=target_prompt,
                positive=positive,
                correction=correction,
                gate_lane=self.last_gate_lane,
            )
            msg = f"[{BRAND_NAME}] recorded `{'good' if positive else 'bad'}` gate feedback"
            if res.get("override_labels"):
                msg += f" -> route={res['override_labels']['route_lane']}"
            if res.get("lesson_saved"):
                msg += " + saved corrective lesson to `lessons.md` & `kb.db`"
            self._print_note(msg, style="ok" if positive else "warn")
            return

        if cmd == "/checkpoint":
            sub = arg.split(maxsplit=1)
            act = sub[0].lower() if sub else "list"
            rest = sub[1].strip() if len(sub) > 1 else ""
            if act in ("save", "create", "new"):
                res = create_git_checkpoint(self.cwd, label=rest or "manual")
                if res.get("ok"):
                    self._print_note(
                        f"[{BRAND_NAME}] saved git checkpoint `{res['ref']}` ({res['oid']})",
                        style="ok",
                    )
                else:
                    self._print_note(f"[{BRAND_NAME}] checkpoint error: {res.get('error')}", style="err")
                return
            if act in ("restore", "rollback"):
                res = restore_git_checkpoint(self.cwd, ref=rest)
                if res.get("ok"):
                    bk = f" (pre-restore backup: {res['safety_backup']})" if res.get("safety_backup") else ""
                    self._print_note(
                        f"[{BRAND_NAME}] restored `{res['restored_ref']}` ({res['oid']}){bk}",
                        style="ok",
                    )
                else:
                    self._print_note(f"[{BRAND_NAME}] restore error: {res.get('error')}", style="err")
                return
            listing = list_git_checkpoints(self.cwd, limit=15)
            if not listing.get("ok"):
                self._print_note(f"[{BRAND_NAME}] {listing.get('error')}", style="warn")
                return
            cps = listing.get("checkpoints") or []
            if not cps:
                self._print_note(f"[{BRAND_NAME}] no checkpoints saved yet. Use `/checkpoint save [label]`.", style="muted")
                return
            body = "\n".join(f"{c['oid']}  {c['ref']}  ({c['created']})" for c in cps)
            self.console.print(Panel(Text(body), title="Git Checkpoints", border_style=ACCENT_HEX))
            return

        if cmd == "/load":
            snap = sample_system_load()
            budget = self.governor.current_budget(snap)
            ctx_chars = sum(len(json.dumps(m, default=str)) for m in self.messages)
            payload = {
                "pressure": snap.pressure,
                "mem_available_gib": snap.mem_available_gib,
                "mem_total_gib": snap.mem_total_gib,
                "swap_free_gib": snap.swap_free_gib,
                "load_1m": snap.load_1m,
                "active_context_chars": ctx_chars,
                "max_context_chars": budget.max_context_chars,
                "max_thinking_under_load": budget.max_thinking,
                "inference_stats": self.governor.stats.summary(),
            }
            self.console.print(Panel(Text(json.dumps(payload, indent=2)), title="Harness Load Governor", border_style=ACCENT_HEX))
            return

        if cmd == "/build":
            tasks_root = self.memory.root / "tasks"
            if not arg or arg.lower() == "status":
                plan_files = sorted(tasks_root.glob("*/plan.json"), key=lambda p: p.stat().st_mtime, reverse=True) if tasks_root.is_dir() else []
                if not plan_files:
                    self._print_note("No `/build` plans yet. Run `/build <application goal>`.", style="muted")
                    return
                lines_out: list[str] = []
                for pf in plan_files[:8]:
                    pl = ProjectPlan.load(pf)
                    done_n = sum(1 for m in pl.milestones if m.status == "done")
                    lines_out.append(f"- {pl.job_id}: {pl.title} [{done_n}/{len(pl.milestones)} milestones done]")
                self.console.print(Panel(Text("\n".join(lines_out)), title="Saved Build Plans", border_style=ACCENT_HEX))
                return

            if not self.status.online:
                await self.poll_server()
            if not self.status.online:
                self._print_note(f"[{BRAND_NAME}] engine offline — run `/start` first.", style="warn")
                return

            is_resume = arg.lower() == "resume" or arg.lower().startswith("resume ")
            if is_resume:
                target_job = arg[6:].strip()
                plan_files = sorted(tasks_root.glob("*/plan.json"), key=lambda p: p.stat().st_mtime, reverse=True) if tasks_root.is_dir() else []
                chosen = (
                    tasks_root / target_job / "plan.json"
                    if target_job
                    else (plan_files[0] if plan_files else None)
                )
                if not chosen or not chosen.is_file():
                    self._print_note("No matching build plan found to resume.", style="warn")
                    return
                plan = ProjectPlan.load(chosen)
                plan_root = Path(plan.root_dir).resolve()
                if plan_root.is_dir():
                    self.cwd = plan_root
                    self.policy.set_cwd(self.cwd)
                    if self.workspace.path != plan_root:
                        self.workspace = open_project_workspace(self.memory.root, plan_root)
                plan_summary = format_plan_summary(plan)
                self.console.print(
                    Panel(
                        Text(plan_summary),
                        title=f"{self.brand_label} · Resuming Plan ({plan.job_id})",
                        border_style=ACCENT_HEX,
                    )
                )
            else:
                explicit_dir = extract_target_dir_from_goal(arg)
                if explicit_dir is not None:
                    explicit_dir.mkdir(parents=True, exist_ok=True)
                    self.workspace = open_project_workspace(self.memory.root, explicit_dir)
                    self.cwd = self.workspace.path
                    self.policy.set_cwd(self.cwd)
                    self._print_note(f"◇ target workspace -> `{self.cwd}`", style=ACCENT_HEX)
                self.memory.log_message("user", f"/build {arg}")
                env_snap = await asyncio.to_thread(probe_workspace_toolchain, self.cwd)
                matched_pb = load_matching_playbook(arg)
                if matched_pb:
                    self._print_note(f"◇ matched playbook -> `skills/{matched_pb[0]}.md`", style="muted")
                self._print_note("◇ Stage 1 Probe complete · Stage 2 drafting Architecture Blueprint & Contracts...", style=ACCENT_HEX)
                self._print_note("◇ Stage 2/6 · Drafting Blueprint (effort: high -> execution: low)...", style=ACCENT_HEX)
                build_out = self.console.file
                build_tty = bool(getattr(build_out, "isatty", lambda: False)())

                def _on_build_bp_progress(msg: str) -> None:
                    if self._gui_emit is not None:
                        self._emit_gui("status", text=msg)
                    elif "retrying" in msg:
                        if build_tty:
                            build_out.write("\r\033[K")
                            build_out.flush()
                        self._print_note(f"  · {msg}", style="warn")
                    elif build_tty:
                        build_out.write(f"\r\033[K\033[38;2;140;140;152m◇ {msg} · Ctrl+C to stop\033[0m")
                        build_out.flush()

                try:
                    plan = await draft_project_blueprint(
                        client=self.client,
                        model=self._active_model(),
                        root=self.cwd,
                        goal=arg,
                        governor=self.governor,
                        env_snapshot=env_snap,
                        playbook=matched_pb,
                        tasks_root=tasks_root,
                        on_progress=_on_build_bp_progress,
                    )
                except asyncio.CancelledError:
                    msg = f"/build cancelled during Stage 2 planning (workspace: `{self.cwd}`)."
                    self.last_answer = msg
                    self.memory.log_message("assistant", msg)
                    self._print_note(msg, style="warn")
                    return
                except Exception as exc:
                    msg = f"Blueprint generation failed: {exc}"
                    self.last_answer = msg
                    self.memory.log_message("assistant", msg)
                    self._print_note(msg, style="err")
                    return
                finally:
                    if build_tty:
                        build_out.write("\r\033[K")
                        build_out.flush()
                    if self._gui_emit is not None:
                        self._emit_gui("status", text="")
                plan.save(tasks_root)
                plan_summary = format_plan_summary(plan)
                self.memory.log_message("assistant", f"[Implementation Plan · {plan.job_id}]\n{plan_summary}")
                self.console.print(
                    Panel(
                        Text(plan_summary),
                        title=f"{self.brand_label} · Implementation Plan ({plan.job_id})",
                        border_style=ACCENT_HEX,
                    )
                )
                self._print_note(
                    f"◇ Saved blueprint `{plan.job_id}` -> `{tasks_root / plan.job_id / 'BLUEPRINT.md'}` "
                    f"({len(plan.milestones)} milestones, {len(plan.all_files())} files)",
                    style="ok",
                )
                approved = await self._confirm_build_plan(plan)
                if not approved:
                    pause_msg = (
                        f"Build `{plan.job_id}` paused after Implementation Plan. "
                        f"Review `{tasks_root / plan.job_id / 'BLUEPRINT.md'}` or run `/resume-build {plan.job_id}` to proceed."
                    )
                    self.last_answer = pause_msg
                    self.memory.log_message("assistant", pause_msg)
                    self._print_note(pause_msg, style="muted")
                    return

            b_out = self.console.file
            b_tty = bool(getattr(b_out, "isatty", lambda: False)())

            def _on_b_progress(msg: str) -> None:
                if self._gui_emit is not None:
                    self._emit_gui("status", text=msg)
                elif b_tty:
                    if msg:
                        b_out.write(f"\r\033[K\033[38;2;140;140;152m◇ {msg} · Ctrl+C to stop\033[0m")
                    else:
                        b_out.write("\r\033[K")
                    b_out.flush()

            def _b_notify(msg: str) -> None:
                if b_tty:
                    b_out.write("\r\033[K")
                    b_out.flush()
                self._print_note(msg, style=ACCENT_HEX)

            try:
                build_res = await run_project_build(
                    plan=plan,
                    client=self.client,
                    model=self._active_model(),
                    memory=self.memory,
                    policy=self.policy,
                    governor=self.governor,
                    undo_stack=self.undo_stack,
                    file_state=self.file_state,
                    sandbox_mode=self.sandbox_mode,
                    approve_fn=self._request_approval,
                    notify=_b_notify,
                    on_progress=_on_b_progress,
                    heavy_cmd_runner=self._run_gradle_with_model_yield,
                    run_self_heal=bool(plan.required_tools),
                    run_goldfish=bool(plan.autonomous),
                )
            except asyncio.CancelledError:
                msg = f"/build cancelled during build `{plan.job_id}`. Resume anytime with `/resume-build {plan.job_id}`."
                self.last_answer = msg
                self.memory.log_message("assistant", msg)
                self._print_note(msg, style="warn")
                return
            finally:
                if b_tty:
                    b_out.write("\r\033[K")
                    b_out.flush()
                if self._gui_emit is not None:
                    self._emit_gui("status", text="")
            res_json = json.dumps(build_res, indent=2, ensure_ascii=False)
            self.last_answer = res_json
            self.memory.log_message("assistant", f"[Build {'Complete' if build_res['ok'] else 'Stopped'} · {plan.job_id}]\n{res_json}")
            self.console.print(
                Panel(
                    Text(res_json),
                    title=f"Build {'Complete' if build_res['ok'] else 'Stopped'} ({plan.job_id})",
                    border_style="#98C379" if build_res["ok"] else "#E06C75",
                )
            )
            return

        if cmd == "/compact":
            before = len(self.messages)
            if before <= 2:
                self._print_note(f"[{BRAND_NAME}] history already compact ({before} messages).", style="muted")
                return
            keep_last = 4
            summary_ok = False
            if self.status.online and before > keep_last:
                head = self.messages[:-keep_last]
                tail = self.messages[-keep_last:]
                transcript = "\n".join(
                    f"- {m.get('role')}: {' '.join(str(m.get('content') or '').split())[:350]}"
                    for m in head[-16:]
                    if m.get("role") in ("user", "assistant", "tool") and m.get("content")
                )
                focus_note = f" Focus especially on: {arg}." if arg else ""
                prompt_msg = [
                    {
                        "role": "system",
                        "content": "Summarize prior conversation turns into crisp, factual bullet points preserving file paths, numbers, decisions, and open issues.",
                    },
                    {"role": "user", "content": f"Summarize cleanly:{focus_note}\n\n{transcript}"},
                ]
                chunks: list[str] = []
                try:
                    async with contextlib.aclosing(
                        self.client.stream_chat(
                            model=self._active_model(),
                            messages=prompt_msg,
                            thinking_level="off",
                            tools=None,
                            max_tokens=400,
                        )
                    ) as st:
                        async for ev in st:
                            if ev.kind == "content":
                                chunks.append(ev.text)
                    summary_txt = "".join(chunks).strip()
                    if summary_txt:
                        self.messages = [{"role": "user", "content": f"[Compacted context summary]\n{summary_txt}"}, *tail]
                        summary_ok = True
                except Exception:
                    summary_ok = False
            if not summary_ok:
                self.messages = compact_history(self.messages, keep_last=keep_last)
            self.last_prompt_tokens = 0
            kind_lbl = "smart-compacted" if summary_ok else "compacted"
            self._print_note(f"[{BRAND_NAME}] {kind_lbl} {before} -> {len(self.messages)} messages.", style=ACCENT_HEX)
            return

        if cmd == "/undo":
            steps = 1
            if arg.isdigit():
                steps = max(1, min(20, int(arg)))
            restored = self.undo_stack.undo(steps=steps)
            if not restored:
                self._print_note(f"[{BRAND_NAME}] nothing left on file undo stack.", style="muted")
            else:
                for line in restored:
                    self._print_note(f"[{BRAND_NAME}] {line}", style="ok")
            return

        if cmd == "/plan":
            if arg in PLAN_MODES:
                self.plan_mode = arg
                self._print_note(f"[{BRAND_NAME}] plan -> {arg}", style=ACCENT_HEX)
            else:
                self._print_note(f"Current plan mode: {self.plan_mode} | Valid: {', '.join(PLAN_MODES)}", style=ACCENT_HEX)
            return

        if cmd == "/screen":
            question = arg or "Describe what is currently on my screen and help with any error or issue you see."
            self._print_note(f"[{self.brand_label}] capturing screen...", style=ACCENT_HEX)
            try:
                shot = await asyncio.to_thread(capture_screenshot)
                data_url = await asyncio.to_thread(encode_image_data_url, shot)
            except Exception as exc:
                self._print_note(f"Screenshot failed: {exc}", style="err")
                return
            self._print_note(f"[{self.brand_label}] attached {shot.name} — analyzing...", style=ACCENT_HEX)
            self._pending_pre_turn_msg_len = len(self.messages)
            self.messages.append(
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": question},
                        {"type": "image_url", "image_url": {"url": data_url}},
                    ],
                }
            )
            self.memory.log_message("user", f"[screen] {question}")
            await self._run_cancellable_turn()
            return

        if cmd == "/voice":
            secs = 5.0
            if arg:
                try:
                    secs = float(arg)
                except ValueError:
                    self._print_note(f"[{BRAND_NAME}] usage: /voice [seconds] (e.g. /voice 6)", style="warn")
                    return
            caps = check_voice_capabilities()
            if not caps.get("ready"):
                msg = (
                    f"[{BRAND_NAME}] voice recorder={caps.get('recorder') or 'none'}, STT not configured.\n"
                    "Set `BAYMAX_STT_CMD='whisper-cli -m /path/to/ggml-base.en.bin --no-timestamps -f {wav}'` and relaunch."
                )
                self._print_note(msg, style="warn")
                return
            self._print_note(f"[{BRAND_NAME}] listening for {secs:.0f}s via {Path(caps['recorder']).name}...", style=ACCENT_HEX)
            res = await asyncio.to_thread(voice_record_and_transcribe, secs)
            if not res.get("ok"):
                self._print_note(f"[{BRAND_NAME}] voice error: {res.get('error')}", style="err")
                return
            transcript = str(res["text"]).strip()
            self._print_note(f"[{BRAND_NAME}] heard: {transcript}", style="ok")
            self._pending_pre_turn_msg_len = len(self.messages)
            self.messages.append({"role": "user", "content": transcript})
            self.memory.log_message("user", f"[voice] {transcript}")
            await self._run_cancellable_turn()
            return

        if cmd == "/thinking":
            if arg in APP_THINKING_MODES:
                self.thinking_level = arg
                self._print_note(f"[{BRAND_NAME}] thinking -> {arg}", style=ACCENT_HEX)
            else:
                self._print_note(
                    f"Current: {self.thinking_level} | Valid: {', '.join(APP_THINKING_MODES)}",
                    style=ACCENT_HEX,
                )
            return

        if cmd == "/think-view":
            vis = self.toggle_thinking_view()
            note = f"<think> display -> {'visible' if vis else 'collapsed'}"
            if not vis and self.last_reasoning:
                note += f" (last thought had {len(self.last_reasoning)} chars)"
            self._print_note(note, style=ACCENT_HEX)
            if vis and self.last_reasoning:
                self.console.print(Panel(Text(self.last_reasoning, style="think"), title="Last Thought", border_style=THINKING_HEX))
            return

        if cmd == "/mode":
            try:
                self.policy.mode = PermissionMode(arg)
                self._print_note(
                    f"[{BRAND_NAME}] mode -> {self.policy.mode.value} ({PERMISSION_BRIEFS[self.policy.mode]})",
                    style=ACCENT_HEX,
                )
            except ValueError:
                lines_txt = "\n".join(
                    f"  {'*' if m == self.policy.mode else ' '} {PERMISSION_BRIEFS[m]}"
                    for m in PermissionMode.cycle_order()
                )
                self._print_note(f"Permission modes:\n{lines_txt}", style=ACCENT_HEX)
            return

        if cmd == "/profile":
            if not arg:
                for name, p in PROFILES.items():
                    mark = f"*{name}" if name == self.profile_name else f" {name}"
                    self._print_note(f"  {mark:<10} {p.summary}", style=ACCENT_HEX if name == self.profile_name else "muted")
                return
            try:
                prof = resolve_profile(arg)
            except ValueError as exc:
                self._print_note(str(exc), style="err")
                return
            self.profile_name = prof.name
            if self.status.online:
                self._print_note(f"Switching {BRAND_NAME} to profile `{prof.name}`...", style=ACCENT_HEX)
                await asyncio.to_thread(stop_engine, self.engine_paths)
                res = await asyncio.to_thread(start_engine, profile_name=prof.name, paths=self.engine_paths)
                await self.poll_server()
                self._print_note(f"Engine {res.get('status')} on `{prof.name}`.", style="ok")
            else:
                self._print_note(f"Profile set to `{prof.name}` (run /start to launch).", style=ACCENT_HEX)
            return

        if cmd == "/start":
            if self.engine_kind == "jarvis":
                self._print_note(f"Starting {self.brand_label} ({self.jarvis_tier})...", style=ACCENT_HEX)
                try:
                    res = await asyncio.to_thread(
                        start_jarvis_server,
                        tier=self.jarvis_tier,
                        paths=self.engine_paths,
                    )
                    await self.poll_server()
                    self._print_note(f"Ready: {res.get('status')} ({res.get('alias')})", style="ok")
                except Exception as exc:
                    self._print_note(f"Start failed: {exc}", style="err")
                return
            prof_name = self.profile_name
            if arg:
                try:
                    prof_name = resolve_profile(arg).name
                except ValueError as exc:
                    self._print_note(str(exc), style="err")
                    return
                self.profile_name = prof_name
            self._print_note(f"Starting {BRAND_NAME} ({prof_name}) on 4P compute / 4E I/O...", style=ACCENT_HEX)
            try:
                res = await asyncio.to_thread(start_engine, profile_name=prof_name, paths=self.engine_paths)
                await self.poll_server()
                self._print_note(f"Ready: {res.get('status')} ({res.get('profile')})", style="ok")
                for w in res.get("warnings") or []:
                    self._print_note(f"Warning: {w}", style="warn")
            except Exception as exc:
                self._print_note(f"Start failed: {exc}", style="err")
            return

        if cmd == "/stop":
            if self.engine_kind == "jarvis":
                res = await asyncio.to_thread(stop_jarvis_server, self.engine_paths)
                await self.poll_server()
                self._print_note(f"Jarvis stopped PIDs: {res.get('stopped_pids')} | offline={res.get('offline')}", style=ACCENT_HEX)
                return
            res = await asyncio.to_thread(stop_engine, self.engine_paths)
            await self.poll_server()
            self._print_note(f"Stopped PIDs: {res.get('stopped_pids')} | offline={res.get('offline')}", style=ACCENT_HEX)
            return

        if cmd == "/hardware":
            topo = await asyncio.to_thread(discover_topology)
            for line in topo.summary_lines():
                self._print_note(line, style=ACCENT_HEX if "Topology:" in line or "ISA:" in line else "muted")
            return

        if cmd == "/status":
            await self.poll_server()
            if self.engine_kind == "jarvis":
                jsnap = await asyncio.to_thread(jarvis_status_snapshot, self.engine_paths)
                self._print_note(self.format_status_summary(), style=ACCENT_HEX)
                self._print_note(f"Jarvis online={jsnap['online']} tier={jsnap['tier']} proc={jsnap['process']}", style="muted")
                return
            snap = await asyncio.to_thread(engine_status_snapshot, self.engine_paths)
            self._print_note(self.format_status_summary(), style=ACCENT_HEX)
            self._print_note(
                f"Binary: {snap.get('active_engine_bin')} (custom_native={snap.get('using_custom_native')})",
                style="muted",
            )
            for pr in snap.get("processes", []):
                self._print_note(
                    f"  [{pr['role']}] pid={pr['pid']} comm={pr['comm']} cpus={pr['cpus_allowed']} rss={pr['rss_gib']:.2f} GiB",
                    style="muted",
                )
            return

        if cmd == "/tools":
            if arg == "on":
                self.policy.tools_enabled = True
            elif arg == "off":
                self.policy.tools_enabled = False
            elif arg == "clear":
                self.policy.clear_session_rules()
                self._print_note("Cleared session tool allow-rules.", style=ACCENT_HEX)
                return
            else:
                self._print_note(
                    f"Tools: {'ON' if self.policy.tools_enabled else 'OFF'} | "
                    f"tools={sorted(self.policy.allowed_tools)} cmds={sorted(self.policy.allowed_cmd_prefixes)}",
                    style=ACCENT_HEX,
                )
                return
            self._print_note(f"Tools {'enabled' if self.policy.tools_enabled else 'disabled'}.", style=ACCENT_HEX)
            return

        if cmd == "/temp":
            if arg == "default":
                self.temperature = None
                self._print_note("Temperature reset to engine default.", style=ACCENT_HEX)
            else:
                try:
                    t = float(arg)
                    if not 0.0 <= t <= 2.0:
                        raise ValueError
                    self.temperature = t
                    self._print_note(f"Temperature -> {t}", style=ACCENT_HEX)
                except ValueError:
                    self._print_note("Usage: /temp <0.0-2.0|default>", style="warn")
            return

        if cmd == "/deep":
            low = arg.lower()
            if not arg:
                cycle = ("off", "auto", "on")
                self.deep_mode = cycle[(cycle.index(self.deep_mode) + 1) % len(cycle)]
                self._print_note(f"[{BRAND_NAME}] deep critic mode -> {self.deep_mode}", style=ACCENT_HEX)
                return
            if low in ("off", "auto", "on"):
                self.deep_mode = low
                self._print_note(f"[{BRAND_NAME}] deep critic mode -> {self.deep_mode}", style=ACCENT_HEX)
                return
            if low.startswith("best "):
                best_prompt = arg[5:].strip()
                if not best_prompt:
                    self._print_note("Usage: /deep best <prompt>", style="warn")
                    return
                await self._run_best_of_two_turn(best_prompt)
                return
            self._one_shot_deep = True
            self.console.print(Rule(style="#2d2d35"))
            pre_len = len(self.messages)
            self.messages.append({"role": "user", "content": arg})
            self.memory.log_message("user", arg)
            await self._run_cancellable_turn(pre_turn_msg_len=pre_len)
            return

        if cmd == "/tdd":
            if not arg:
                self._print_note("Usage: /tdd <task>", style="warn")
                return
            self._one_shot_tdd = True
            tdd_prompt = (
                "[TDD Verify-and-Repair Workflow: 1) inspect symbols with `read_symbol`/`find_references`, "
                "2) write/run a failing reproduction test first, 3) apply minimal surgical edits, "
                "4) run `run_checks` until 100% green, 5) review diff and summarize verified results.]\n"
                f"{arg}"
            )
            self.console.print(Rule(style="#2d2d35"))
            pre_len = len(self.messages)
            self.messages.append({"role": "user", "content": tdd_prompt})
            self.memory.log_message("user", tdd_prompt)
            await self._run_cancellable_turn(pre_turn_msg_len=pre_len)
            return

        if cmd == "/gates":
            parts = arg.split(maxsplit=1) if arg else []
            sub = parts[0].lower() if parts else "status"
            rest = parts[1].strip() if len(parts) > 1 else ""
            gates = load_gates(self.cwd)
            if sub == "status":
                if not gates:
                    self._print_note(f"[{BRAND_NAME}] no GATES.json locked in {self.cwd}. Add via `/gates add <cmd>`.", style="muted")
                    return
                for g in gates:
                    self._print_note(f"  - [{g.id}] `{g.cmd}` (expect exit {g.expect_exit}" + (f", /{g.expect_regex}/" if g.expect_regex else "") + ")", style="#d0d0d8")
                return
            if sub == "add":
                if not rest:
                    self._print_note("Usage: /gates add <check command>", style="warn")
                    return
                gates.append(GateSpec(id=f"gate_{len(gates) + 1}", cmd=rest, expect_exit=0))
                gp = save_gates(self.cwd, gates)
                self._print_note(f"[{BRAND_NAME}] saved {len(gates)} gate(s) -> {gp}", style=ACCENT_HEX)
                return
            if sub == "clear":
                gp = self.cwd / ".baymax-gates.json"
                if gp.is_file():
                    gp.unlink()
                self._print_note(f"[{BRAND_NAME}] cleared GATES.json in {self.cwd}", style=ACCENT_HEX)
                return
            if sub == "run":
                if not gates:
                    self._print_note("No gates configured. Add one via `/gates add <cmd>`.", style="warn")
                    return
                async with self._live_status_ticker(f"{BRAND_NAME} verifying {len(gates)} gate(s)"):
                    rep = await asyncio.to_thread(verify_gates, self.cwd, gates, sandbox_mode=self.sandbox_mode)
                self._print_note(f"◇ {rep.summary()}", style="ok" if rep.all_passed else "warn")
                for gr in rep.results:
                    if not gr.passed and gr.output_tail:
                        self._print_note(f"  [{gr.id}] {gr.output_tail[:300]}", style="muted")
                return
            self._print_note("Usage: /gates [status|run|add <cmd>|clear]", style="warn")
            return

        if cmd == "/goldfish":
            if not self.status.online:
                self._print_note(f"[{BRAND_NAME}] engine offline — start it first.", style="warn")
                return
            focus = arg or self.last_prompt_text or "Review current workspace diff for risks and hidden assumptions."
            diff_dig = await asyncio.to_thread(collect_diff_digest, self.cwd, [])
            if not diff_dig:
                try:
                    gp = subprocess.run(
                        ["git", "diff", "--stat", "HEAD"],
                        cwd=str(self.cwd),
                        capture_output=True,
                        text=True,
                        timeout=4,
                        check=False,
                    )
                    diff_dig = (gp.stdout or "").strip() if gp.returncode == 0 else ""
                except (OSError, subprocess.SubprocessError):
                    diff_dig = ""
            if not diff_dig:
                diff_dig = (self.last_answer or focus)[:2000]
            gates = load_gates(self.cwd)
            async with self._live_status_ticker(f"{BRAND_NAME} Goldfish blind review (Elephant KV parked)"):
                verdict = await run_goldfish_review(
                    spec_or_goal=focus,
                    diff_digest=diff_dig,
                    gates=gates,
                    client=self.client,
                    model=self._active_model(),
                    inference_lock=self.governor.inference_lock,
                )
            st = "ok" if verdict.get("passed") else "warn"
            self._print_note(
                f"◇ Goldfish: {'passed' if verdict.get('passed') else 'flagged issues'}",
                style=st,
            )
            for r in verdict.get("blind_risks") or []:
                self._print_note(f"  risk: {r}", style=ACCENT_HEX)
            for mc in verdict.get("missing_checks") or []:
                self._print_note(f"  missing check: {mc}", style="muted")
            if sn := verdict.get("simplify_note"):
                self._print_note(f"  ponytail: {sn}", style="muted")
            return

        if cmd == "/all":
            self.workspace = system_workspace(self.memory.root)
            self.cwd = self.workspace.path
            self.policy.set_cwd(self.cwd)
            self.file_state.clear()
            self.undo_stack.clear()
            self._print_note(f"[{BRAND_NAME}] workspace -> system-wide all-chat ({self.cwd})", style=ACCENT_HEX)
            return

        if cmd == "/project":
            parts = arg.split(maxsplit=1) if arg else []
            sub = parts[0].lower() if parts else "status"
            rest = parts[1].strip() if len(parts) > 1 else ""
            if sub == "status":
                root_dir = load_projects_root(self.memory.root)
                self._print_note(
                    f"[{BRAND_NAME}] mode={self.workspace.mode} ({self.workspace.label}) · cwd={self.cwd} · scratch_root={root_dir}",
                    style=ACCENT_HEX,
                )
                return
            if sub == "dir":
                if not rest:
                    self._print_note(f"scratch root: {load_projects_root(self.memory.root)}", style=ACCENT_HEX)
                    return
                saved = save_projects_root(self.memory.root, Path(rest))
                self._print_note(f"[{BRAND_NAME}] scratch projects root -> {saved}", style=ACCENT_HEX)
                return
            if sub == "all":
                self.workspace = system_workspace(self.memory.root)
                self.cwd = self.workspace.path
                self.policy.set_cwd(self.cwd)
                self.file_state.clear()
                self.undo_stack.clear()
                self._print_note(f"[{BRAND_NAME}] workspace -> system-wide all-chat ({self.cwd})", style=ACCENT_HEX)
                return
            if sub == "list":
                items = list_projects(self.memory.root)
                if not items:
                    self._print_note(f"No workspaces yet under {load_projects_root(self.memory.root)}", style="muted")
                    return
                for it in items:
                    self._print_note(f"  [{it['mode']}] {it['name']} -> {it['path']}", style="#d0d0d8")
                return
            if sub == "new":
                self.workspace = create_scratch_workspace(self.memory.root, name=rest)
                self.cwd = self.workspace.path
                self.policy.set_cwd(self.cwd)
                self.file_state.clear()
                self.undo_stack.clear()
                self._print_note(f"[{BRAND_NAME}] scratch workspace -> {self.cwd}", style=ACCENT_HEX)
                try:
                    res = await asyncio.to_thread(self.memory.kb.index_path, self.cwd, source_kind="workspace")
                    self._print_note(f"  mapped {res.get('indexed', 0)} file(s) into kb.db", style="muted")
                except Exception:
                    pass
                return
            if sub == "open":
                if not rest:
                    self._print_note("Usage: /project open <path>", style="warn")
                    return
                try:
                    self.workspace = open_project_workspace(self.memory.root, Path(rest))
                except FileNotFoundError as exc:
                    self._print_note(str(exc), style="err")
                    return
                self.cwd = self.workspace.path
                self.policy.set_cwd(self.cwd)
                self.file_state.clear()
                self.undo_stack.clear()
                self._print_note(f"[{BRAND_NAME}] project -> {self.cwd}", style=ACCENT_HEX)
                try:
                    async with self._live_status_ticker(f"{BRAND_NAME} mapping {self.cwd.name}/"):
                        res = await asyncio.to_thread(self.memory.kb.index_path, self.cwd, source_kind="workspace")
                    self._print_note(
                        f"  mapped {res.get('indexed', 0)} indexed ({res.get('skipped', 0)} cached, {res.get('total_chunks', 0)} chunks)",
                        style="muted",
                    )
                except Exception:
                    pass
                return
            self._print_note("Usage: /project [new [name]|open <path>|all|dir <path>|list]", style="warn")
            return

        if cmd == "/cwd":
            target = Path(arg).expanduser()
            if not target.is_absolute():
                target = self.cwd / target
            if target.is_dir():
                self.cwd = target.resolve()
                self.policy.set_cwd(self.cwd)
                self._print_note(f"cwd -> {self.cwd}", style=ACCENT_HEX)
            else:
                self._print_note(f"Directory does not exist: {target}", style="err")
            return

        if cmd == "/copy":
            if not self.last_answer:
                self._print_note("No reply yet to copy.", style="muted")
            else:
                self._print_note(_copy_clipboard(self.last_answer), style=ACCENT_HEX)
            return

        if cmd == "/clear":
            self.messages.clear()
            self._reset_session_prefix()
            self.memory.start_new_session()
            self.last_answer = ""
            self.last_reasoning = ""
            self.last_prompt_tokens = 0
            self.last_decode_tok_s = None
            self.last_ttft_s = None
            self._print_note(f"[{BRAND_NAME}] conversation cleared.", style=ACCENT_HEX)
            return

        self._print_note(f"Unknown command `{cmd}`. Try /help.", style="warn")

    async def _run_autonomous_fsm(self, goal: str) -> None:
        """Run the full 6-stage autonomous workflow FSM (probe -> blueprint -> self-heal -> milestones -> verify -> report)."""
        if not self.status.online:
            await self.poll_server()
        if not self.status.online:
            self._print_note(f"[{BRAND_NAME}] engine offline — run `/start` first.", style="warn")
            return

        explicit_dir = extract_target_dir_from_goal(goal)
        if explicit_dir is not None:
            explicit_dir.mkdir(parents=True, exist_ok=True)
            self.workspace = open_project_workspace(self.memory.root, explicit_dir)
            self.cwd = self.workspace.path
            self.policy.set_cwd(self.cwd)
            self._print_note(f"◇ target workspace -> `{self.cwd}`", style=ACCENT_HEX)
        elif self.workspace.mode == "system":
            _STOP = {
                "so", "i", "want", "need", "a", "an", "the", "please", "make", "build", "create",
                "me", "for", "that", "would", "be", "to", "with", "in", "and", "my", "of", "like",
                "also", "it", "into", "on", "this", "just", "hey", "ok", "okiee", "app", "project",
            }
            words = [w for w in re.findall(r"[a-z0-9]+", goal.lower()) if w not in _STOP and len(w) > 1]
            slug = "-".join((words or re.findall(r"[a-z0-9]+", goal.lower()))[:3]) or "auto"
            self.workspace = create_scratch_workspace(self.memory.root, name=slug)
            self.cwd = self.workspace.path
            self.policy.set_cwd(self.cwd)
            self._print_note(f"◇ created scratch workspace -> `{self.cwd}`", style=ACCENT_HEX)

        self.memory.log_message("user", f"/auto {goal}")
        self._auto_fsm_active = True
        prev_auto = bool(getattr(self.policy, "autonomous_local", False))
        if self.policy.mode in (PermissionMode.AUTO_EDIT, PermissionMode.YOLO):
            self.policy.autonomous_local = True
        tasks_root = self.memory.root / "tasks"
        try:
            self._print_note("◇ Stage 1/6 · Probing workspace & installed toolchain...", style=ACCENT_HEX)
            env_snap = await asyncio.to_thread(probe_workspace_toolchain, self.cwd)
            self._print_note(format_env_summary(env_snap), style="muted")

            plan_effort = "low" if self.governor.current_budget().pressure == "critical" else "xhigh"
            self._print_note(
                f"◇ Stage 2/6 · Drafting Blueprint, contracts & acceptance gates (planning effort: {plan_effort} -> execution: low)...",
                style=ACCENT_HEX,
            )
            matched_pb = load_matching_playbook(goal)
            if matched_pb:
                self._print_note(f"◇ matched playbook -> `skills/{matched_pb[0]}.md`", style="muted")

            stage2_out = self.console.file
            stage2_tty = bool(getattr(stage2_out, "isatty", lambda: False)())

            def _on_bp_progress(msg: str) -> None:
                if self._gui_emit is not None:
                    self._emit_gui("status", text=msg)
                elif "retrying" in msg:
                    if stage2_tty:
                        stage2_out.write("\r\033[K")
                        stage2_out.flush()
                    self._print_note(f"◇ {msg}", style="warn")
                elif stage2_tty:
                    stage2_out.write(f"\r\033[K\033[38;2;140;140;152m◇ {msg} · Ctrl+C to stop\033[0m")
                    stage2_out.flush()

            try:
                plan = await draft_project_blueprint(
                    client=self.client,
                    model=self._active_model(),
                    root=self.cwd,
                    goal=goal,
                    governor=self.governor,
                    env_snapshot=env_snap,
                    autonomous=True,
                    playbook=matched_pb,
                    tasks_root=tasks_root,
                    on_progress=_on_bp_progress,
                )
            except asyncio.CancelledError:
                msg = f"/auto cancelled during Stage 2 planning (workspace: `{self.cwd}`)."
                self.last_answer = msg
                self.memory.log_message("assistant", msg)
                self._print_note(msg, style="warn")
                return
            except Exception as exc:
                msg = f"Blueprint generation failed: {exc}"
                self.last_answer = msg
                self.memory.log_message("assistant", msg)
                self._print_note(msg, style="err")
                return
            finally:
                if stage2_tty:
                    stage2_out.write("\r\033[K")
                    stage2_out.flush()
                if self._gui_emit is not None:
                    self._emit_gui("status", text="")
            plan.save(tasks_root)
            plan_summary = format_plan_summary(plan)
            self.memory.log_message("assistant", f"[Implementation Plan · {plan.job_id}]\n{plan_summary}")
            self.console.print(
                Panel(
                    Text(plan_summary),
                    title=f"{self.brand_label} · Implementation Plan ({plan.job_id})",
                    border_style=ACCENT_HEX,
                )
            )
            self._print_note(
                f"◇ Saved `{plan.job_id}` -> `{tasks_root / plan.job_id / 'BLUEPRINT.md'}` "
                f"({len(plan.milestones)} milestones, {len(plan.all_files())} files)",
                style="ok",
            )

            def _on_build_progress(msg: str) -> None:
                if self._gui_emit is not None:
                    self._emit_gui("status", text=msg)
                elif stage2_tty:
                    if msg:
                        stage2_out.write(f"\r\033[K\033[38;2;140;140;152m◇ {msg} · Ctrl+C to stop\033[0m")
                    else:
                        stage2_out.write("\r\033[K")
                    stage2_out.flush()

            def _notify_clean(msg: str) -> None:
                if stage2_tty:
                    stage2_out.write("\r\033[K")
                    stage2_out.flush()
                self._print_note(msg, style=ACCENT_HEX)

            try:
                build_res = await run_project_build(
                    plan=plan,
                    client=self.client,
                    model=self._active_model(),
                    memory=self.memory,
                    policy=self.policy,
                    governor=self.governor,
                    undo_stack=self.undo_stack,
                    file_state=self.file_state,
                    sandbox_mode=self.sandbox_mode,
                    approve_fn=self._request_approval,
                    notify=_notify_clean,
                    on_progress=_on_build_progress,
                    heavy_cmd_runner=self._run_gradle_with_model_yield,
                    run_self_heal=True,
                    run_goldfish=True,
                )
            except asyncio.CancelledError:
                msg = f"/auto cancelled during build `{plan.job_id}`. Resume anytime with `/resume-build {plan.job_id}`."
                self.last_answer = msg
                self.memory.log_message("assistant", msg)
                self._print_note(msg, style="warn")
                return
            summary_lines = [
                f"Status: {'COMPLETE' if build_res['ok'] else 'BLOCKED'} (stage={build_res.get('stage')})",
                f"Job ID: `{plan.job_id}` · Workspace: `{self.cwd}`",
                f"Milestones: {len(build_res['completed'])}/{build_res['total_milestones']} done"
                + (f" · failed: {build_res['failed']}" if build_res["failed"] else "")
                + (f" · skipped: {build_res['skipped']}" if build_res.get("skipped") else ""),
            ]
            if build_res.get("error_receipts"):
                for mid, rec_txt in list(build_res["error_receipts"].items())[:2]:
                    summary_lines.append(f"Receipt ({mid}):\n{rec_txt}")
            if build_res.get("tooling_resolved"):
                summary_lines.append(f"Installed locally: {', '.join(build_res['tooling_resolved'])}")
            if build_res.get("artifacts_verified"):
                summary_lines.append(f"Verified artifacts: {', '.join(build_res['artifacts_verified'])}")
            if build_res.get("hard_blockers"):
                summary_lines.append("Hard blockers (needs user):")
                summary_lines.extend(f"  - {b}" for b in build_res["hard_blockers"])
            elif not build_res["ok"]:
                summary_lines.append(f"Resume anytime with `/resume-build {plan.job_id}`.")
            summary_txt = "\n".join(summary_lines)
            self.last_answer = summary_txt
            self.memory.log_message("assistant", summary_txt)
            self.console.print(
                Panel(
                    Text(summary_txt),
                    title=f"{self.brand_label} · Autonomous Result ({plan.job_id})",
                    border_style="#98C379" if build_res["ok"] else "#E06C75",
                )
            )
        finally:
            self.policy.autonomous_local = prev_auto
            self._auto_fsm_active = False

    async def _run_best_of_two_turn(self, prompt: str) -> None:
        """Run `/deep best <prompt>`: generate 2 diverse candidates and let a judge pick/merge."""
        await self._cancel_prefix_warm()
        if not self.configured_model and not self.status.model_id:
            await self.poll_server()
        ctx_msgs = build_request_messages(
            self.cwd,
            self.messages,
            tools_enabled=False,
            memory_note=self.memory.build_context_note(cwd=self.cwd),
        )
        self.console.print(Rule(style="#2d2d35"))
        async with self._live_status_ticker(f"{BRAND_NAME} deep best-of-2 generating & judging"):
            res = await run_best_of_two(
                user_prompt=prompt,
                context_messages=ctx_msgs,
                client=self.client,
                model=self._active_model(),
                inference_lock=self.governor.inference_lock,
            )
        winner = str(res.get("winner") or "A")
        final_txt = str(res.get("final") or "").strip()
        self._print_note(f"◇ deep best-of-2 -> winner: {winner}", style=ACCENT_HEX)
        if final_txt:
            self.console.print(Text(f"◆ {BRAND_NAME} (best-of-2:{winner})", style="brand"))
            stream_out = self.console.file
            is_tty = bool(getattr(stream_out, "isatty", lambda: False)())
            term_w = max(56, min(100, int(getattr(self.console, "width", 84) or 84)))
            md_stream = TerminalMarkdownStream(stream_out.write, is_tty=is_tty, width=term_w)
            md_stream.feed(final_txt)
            md_stream.finish()
            stream_out.flush()
            self.last_answer = final_txt
            self.messages.append({"role": "user", "content": prompt})
            self.messages.append({"role": "assistant", "content": final_txt})
            self.memory.log_message("user", prompt)
            self.memory.log_message("assistant", final_txt)

    async def _confirm_build_plan(self, plan: ProjectPlan) -> bool:
        """Pause after Stage 2 in `/build` mode so the user approves the plan before writes start."""
        if self.approval_handler is not None:
            choice, _reason = await self.approval_handler(
                "build_plan",
                {"job_id": plan.job_id, "title": plan.title, "root_dir": plan.root_dir},
                f"Proceed with build {plan.job_id}",
                format_plan_summary(plan),
            )
            return str(choice).strip().lower() in ("once", "always", "y", "yes")
        prompt_tokens = [
            ("class:prompt", "Proceed with this implementation plan? "),
            ("", "[y] build now  [n] pause here  ❯ "),
        ]
        try:
            with self._pause_mid_turn_keys():
                if self._approval_session is not None:
                    ans = (await self._approval_session.prompt_async(prompt_tokens)).strip().lower()
                else:
                    ans = (await asyncio.to_thread(input, "Proceed with this implementation plan? [y/N]: ")).strip().lower()
        except (EOFError, KeyboardInterrupt):
            return False
        return ans in ("y", "yes")

    async def _request_approval(self, tool_name: str, args: dict[str, Any]) -> tuple[bool, str]:
        decision = self.policy.check(tool_name, args)
        if decision == "allow":
            return True, ""
        if decision == "deny":
            return False, "Tool execution is disabled (/tools on to re-enable)."

        headline, body = preview_tool_call(tool_name, args, self.cwd)
        panel_body = _format_diff_text(body) if body else Text("(no preview)", style="muted")
        self.console.print(
            Panel(
                panel_body,
                title=f"Permission: {headline}",
                subtitle=PERMISSION_BRIEFS[self.policy.mode],
                border_style=ACCENT_HEX,
            )
        )

        if self.approval_handler is not None:
            choice, reason = await self.approval_handler(tool_name, args, headline, body)
        else:
            prompt_tokens = [
                ("class:prompt", "Allow tool? "),
                ("", "[y] once  [a] always session  [n] deny  [Shift+Tab] switch mode  ❯ "),
            ]
            self._pending_approval_ctx = (tool_name, args)
            try:
                with self._pause_mid_turn_keys():
                    if self._approval_session is not None:
                        ans = (await self._approval_session.prompt_async(prompt_tokens)).strip().lower()
                    else:
                        ans = (await asyncio.to_thread(input, "Allow tool? [y/a/n]: ")).strip().lower()
            except (EOFError, KeyboardInterrupt):
                ans = "n"
            finally:
                self._pending_approval_ctx = None

            if ans == "__mode_allow__":
                choice, reason = "once", ""
            elif ans in ("y", "yes", "1"):
                choice, reason = "once", ""
            elif ans in ("a", "always", "2"):
                choice, reason = "always", ""
            else:
                choice, reason = "deny", "Denied by user."

        if choice == "once":
            return True, ""
        if choice == "always":
            rule = self.policy.allow_always(tool_name, args)
            self._print_note(f"[{BRAND_NAME}] allowed {rule} for this session.", style=ACCENT_HEX)
            return True, ""
        return False, reason or "Denied by user."

    _WEB_TOOLS = frozenset({"web_search", "fetch_url", "web_research"})

    @staticmethod
    def _reserve_web_slot(
        tool_name: str,
        parsed_args: dict[str, Any],
        web_state: dict[str, Any] | None,
        *,
        commit: bool,
    ) -> str | None:
        """Enforce duplicate-query dedup and high safety cap instead of a rigid 2-call limit."""
        if tool_name not in BaymaxTerminalApp._WEB_TOOLS or web_state is None:
            return None
        if tool_name == "fetch_url":
            key: tuple[str, ...] = ("fetch_url", str(parsed_args.get("url") or "").strip().lower().rstrip("/"))
        else:
            norm_q = " ".join(str(parsed_args.get("query") or "").lower().split())
            cat = str(parsed_args.get("category") or "auto").lower()
            key = (tool_name, norm_q, cat)
        seen: set[tuple[str, ...]] = web_state.setdefault("seen", set())
        max_calls = int(web_state.get("max_calls", 10))
        if key in seen:
            return (
                "Duplicate web lookup skipped (exact same query/URL already fetched this turn). "
                "Use existing evidence, call `fetch_url` on an unread primary URL, or refine with new terms."
            )
        if int(web_state.get("used", 0)) >= max_calls:
            return (
                f"Web safety limit ({max_calls} calls per turn) reached. Synthesize the final answer "
                "from the verified sources retrieved above."
            )
        if commit:
            seen.add(key)
            web_state["used"] = int(web_state.get("used", 0)) + 1
        return None

    @staticmethod
    def _extract_unread_urls(
        turn_tool_outputs: list[tuple[str, bool, str]],
        web_state: dict[str, Any] | None,
        limit: int = 3,
    ) -> list[str]:
        """Collect up to `limit` direct primary URLs from search results not yet fetched via `fetch_url`."""
        seen_keys: set[tuple[str, ...]] = (web_state or {}).get("seen") or set()
        candidates: list[str] = []
        seen_urls: set[str] = set()
        for name, ok, out in turn_tool_outputs:
            if name not in ("web_search", "web_research") or not ok or not out:
                continue
            try:
                payload = json.loads(out)
            except ValueError:
                continue
            rows = payload.get("results") or payload.get("sources") or []
            if not isinstance(rows, list):
                continue
            for row in rows:
                if not isinstance(row, dict):
                    continue
                u = str(row.get("url") or "").strip()
                if not u.startswith(("http://", "https://")):
                    continue
                if "news.google.com/rss/articles/" in u:
                    continue
                norm = u.rstrip("/")
                if ("fetch_url", norm.lower()) in seen_keys or norm in seen_urls:
                    continue
                seen_urls.add(norm)
                candidates.append(norm)
        # Prefer HuggingFace, GitHub, ArXiv, official docs ahead of generic blogs.
        candidates.sort(
            key=lambda u: 0 if any(d in u.lower() for d in ("huggingface.co", "github.com", "arxiv.org", "ai.google", "docs.")) else 1
        )
        return candidates[:limit]

    def _on_bg_job_complete(self, job: BackgroundJob) -> None:
        mark = "✓" if job.status == "done" else "✗"
        style = "ok" if job.status == "done" else "err"
        note = f"{mark} [Job {job.id} {job.status} · {job.elapsed_s:.1f}s] {job.title}"
        if job.latest_line:
            note += f" — {job.latest_line}"
        self._print_note(note, style=style)
        self._pending_job_notes.append(
            f"[Background Job Update: {job.id} ({job.title}) finished with status={job.status}, exit_code={job.exit_code}, elapsed={job.elapsed_s}s"
            + (f", last_line={job.latest_line!r}" if job.latest_line else "")
            + "]"
        )

    async def _run_gradle_with_model_yield(
        self,
        cmd: str,
        cwd: Path,
        label: str = "Gradle compile",
        kde_ping: bool = False,
        *,
        timeout_s: float = 600.0,
        _stop_fn: Callable[..., Any] | None = None,
        _start_fn: Callable[..., Any] | None = None,
    ) -> tuple[int, str]:
        """Pause the 12.5 GiB local model during Gradle compile, stream live output, and ping on finish."""
        import shutil as _shutil
        import subprocess as _sp

        if is_heavy_gradle_compile(cmd):
            cmd = normalize_gradle_compile_cmd(cmd)
        is_test = bool(os.environ.get("PYTEST_CURRENT_TEST"))
        has_hooks = _stop_fn is not None and _start_fn is not None
        can_yield = (
            self.engine_kind != "jarvis"
            and os.environ.get("BAYMAX_NO_YIELD") != "1"
            and self.status.online
            and (has_hooks or (not is_test and str(getattr(self.client, "base_url", "")).rstrip("/").startswith("http://127.0.0.1:8000")))
        )
        yielded = False
        t0 = time.perf_counter()
        out_lines: list[str] = []
        code = 1
        try:
            if can_yield:
                self._print_note(f"◇ [{BRAND_NAME}] yielding model to free ~12 GiB RAM for {label}...", style=ACCENT_HEX)
                await asyncio.to_thread(_stop_fn or stop_engine, self.engine_paths)
                self.status.online = False
                yielded = True

            self.console.print(Rule(f"{label} (live output · Ctrl+C to cancel)", style=ACCENT_HEX))

            def _on_line(line: str, is_err: bool) -> None:
                out_lines.append(line)
                self.console.print(Text(f"  {line}", style="err" if is_err else "muted"), highlight=False)
                if self._gui_emit is not None:
                    self._emit_gui("status", text=f"{label}: {line[:90]}")

            code, stdout, stderr, timeout_reason = await stream_subprocess(
                ["bash", "-lc", cmd],
                cwd,
                timeout_s=float(timeout_s),
                idle_timeout_s=300.0,
                on_line=_on_line,
            )
            if timeout_reason:
                out_lines.append(f"Timed out ({timeout_reason})")
                code = 124
            combined = "\n".join(out_lines).strip() or (stdout + "\n" + stderr).strip() or "(no output)"
            el_s = time.perf_counter() - t0
            summary = (
                f"{label} SUCCEEDED in {el_s:.1f}s"
                if code == 0
                else f"{label} FAILED (exit {code}) in {el_s:.1f}s"
            )
            self._print_note(f"◇ {summary}", style="ok" if code == 0 else "err")
            if getattr(self.console.file, "isatty", lambda: False)():
                self.console.file.write("\a")
                self.console.file.flush()
            if not is_test:
                if _shutil.which("notify-send"):
                    try:
                        _sp.Popen(
                            ["notify-send", "Baymax · Gradle", summary],
                            stdout=_sp.DEVNULL,
                            stderr=_sp.DEVNULL,
                        )
                    except OSError:
                        pass
                if kde_ping:
                    dev_id = await asyncio.to_thread(_find_kdeconnect_device)
                    if dev_id:
                        try:
                            await asyncio.to_thread(
                                _sp.run,
                                ["kdeconnect-cli", "-d", dev_id, "--ping-msg", summary],
                                capture_output=True,
                                timeout=6,
                                check=False,
                            )
                        except (OSError, _sp.SubprocessError):
                            pass
            return code, combined
        finally:
            if self._gui_emit is not None:
                self._emit_gui("status", text="")
            if yielded:
                self._print_note(f"◇ [{BRAND_NAME}] reloading local model ({self.profile_name})...", style=ACCENT_HEX)
                await asyncio.to_thread(
                    _start_fn or start_engine,
                    profile_name=self.profile_name,
                    paths=self.engine_paths,
                    attached=True,
                    parent_pid=os.getpid(),
                )
                await self.poll_server()
                self._print_note(f"◇ [{BRAND_NAME}] model ready.", style="ok")

    async def _run_foreground_tool_live(
        self,
        t_name: str,
        parsed_args: dict[str, Any],
        headline: str,
        preview: str,
    ) -> ToolResult:
        """Run one tool with immediate visible start banner and live terminal streaming for shell/checks."""
        if (
            t_name in ("run_command", "run_checks")
            and not bool(parsed_args.get("background"))
            and is_heavy_gradle_compile(str(parsed_args.get("command") or ""))
        ):
            code, out = await self._run_gradle_with_model_yield(
                str(parsed_args["command"]),
                self.cwd,
                label="Gradle compile",
                kde_ping=False,
            )
            return ToolResult(ok=(code == 0), summary=f"exit {code} [compile-yield]", output=f"exit_code: {code}\n{out}")
        live_tools = {
            "run_command",
            "run_checks",
            "workload_run",
            "http_download",
            "hf_hub",
            "web_research",
            "web_search",
            "fetch_url",
            "search_files",
            "read_symbol",
            "find_references",
            "spawn_worker",
            "kb_search",
            "repo_map",
            "http_api",
            "git_ops",
        }
        is_tty = bool(getattr(self.console.file, "isatty", lambda: False)())
        stream_out = self.console.file
        width = max(56, min(110, int(getattr(self.console, "width", 90) or 90)))
        t_start = time.perf_counter()
        last_activity_t = t_start
        last_ui_t = 0.0
        printed_lines = 0
        status_active = False

        if t_name in live_tools:
            cmd_line = ""
            if t_name in ("run_command", "workload_run") and parsed_args.get("command"):
                cmd_txt = " ".join(str(parsed_args["command"]).split())
                if len(cmd_txt) > max(40, width - 20):
                    cmd_txt = cmd_txt[: max(37, width - 23)] + "..."
                cmd_line = f" · `{cmd_txt}`"
            self._print_note(f"▸ {headline}{cmd_line}", style=ACCENT_HEX)

        def _clear_live_line() -> None:
            nonlocal status_active
            if status_active and is_tty:
                stream_out.write("\r\033[K")
                stream_out.flush()
                status_active = False

        def _on_live_output(line: str) -> None:
            nonlocal last_ui_t, last_activity_t, printed_lines, status_active
            if t_name not in ("run_command", "run_checks"):
                return
            now = time.perf_counter()
            last_activity_t = now
            elapsed = now - t_start
            is_pct = "%" in line
            # Print distinct log lines up to 20 lines; throttle %/progress lines on a single live TTY row.
            max_line = max(36, width - 18)
            clipped = line if len(line) <= max_line else line[: max_line - 3] + "..."
            if not is_pct and printed_lines < 20:
                _clear_live_line()
                printed_lines += 1
                self.console.print(Text(f"  │ {clipped}", style="muted"))
                last_ui_t = now
                return
            if is_tty and (now - last_ui_t >= 0.14):
                last_ui_t = now
                stream_out.write(f"\r\033[K\033[38;2;140;140;152m  │ [{elapsed:.0f}s] {clipped}\033[0m")
                stream_out.flush()
                status_active = True

        async def _tool_heartbeat() -> None:
            nonlocal status_active
            if not is_tty:
                return
            while True:
                await asyncio.sleep(0.5)
                now_hb = time.perf_counter()
                if now_hb - last_activity_t < 1.0:
                    continue
                el_s = now_hb - t_start
                stream_out.write(
                    f"\r\033[K\033[38;2;140;140;152m  │ running {t_name}... ({el_s:.0f}s · Ctrl+C to stop)\033[0m"
                )
                stream_out.flush()
                status_active = True

        async def _run_spawn_worker(w_args: dict[str, Any]) -> ToolResult:
            w_task = str(w_args.get("task") or "").strip()
            if not w_task:
                return ToolResult(False, "Empty worker task", "Error: `task` cannot be empty.")
            w_role = str(w_args.get("role") or "worker").strip() or "worker"
            w_mode = str(w_args.get("mode") or "read_only").strip().lower()
            w_steps = int(w_args.get("max_steps") or 4)
            raw_focus = w_args.get("focus_paths")
            focus_paths = [str(p) for p in raw_focus] if isinstance(raw_focus, list) else None

            def _worker_progress(msg: str) -> None:
                nonlocal last_activity_t
                last_activity_t = time.perf_counter()
                _clear_live_line()
                self.console.print(Text(f"  │ {msg}", style="muted"))

            async def _worker_exec(sub_name: str, sub_args: dict[str, Any]) -> ToolResult:
                return await execute_tool(
                    sub_name,
                    sub_args,
                    self.cwd,
                    memory=self.memory,
                    undo_stack=self.undo_stack,
                    file_state=self.file_state,
                    sandbox_mode=self.sandbox_mode,
                    job_manager=self.job_manager,
                    on_job_complete=self._on_bg_job_complete,
                )

            w_res = await run_isolated_worker(
                task=w_task,
                role=w_role,
                mode=w_mode,
                max_steps=w_steps,
                focus_paths=focus_paths,
                cwd=self.cwd,
                client=self.client,
                model=self._active_model(),
                inference_lock=self.governor.inference_lock,
                policy=self.policy,
                tool_executor=_worker_exec,
                tool_schemas_fn=lambda: get_tool_schemas(self.unlocked_tool_groups),
                on_progress=_worker_progress,
            )
            used_s = ", ".join(w_res["tools_used"]) if w_res["tools_used"] else "no tools"
            summary = f"worker [{w_role}] done ({w_res['steps']} step(s) · {used_s})"
            return ToolResult(True, summary, json.dumps(w_res, ensure_ascii=False))

        hb_tool: asyncio.Task[None] | None = asyncio.create_task(_tool_heartbeat()) if is_tty else None
        try:
            return await execute_tool(
                t_name,
                parsed_args,
                self.cwd,
                memory=self.memory,
                undo_stack=self.undo_stack,
                file_state=self.file_state,
                sandbox_mode=self.sandbox_mode,
                on_output=_on_live_output,
                job_manager=self.job_manager,
                on_job_complete=self._on_bg_job_complete,
                worker_runner=_run_spawn_worker,
            )
        finally:
            if hb_tool is not None:
                hb_tool.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await hb_tool
            _clear_live_line()

    async def _run_tool_batch(
        self,
        tool_calls: list[dict[str, Any]],
        *,
        web_budget_state: dict[str, Any] | None = None,
        streamed_file_tools: set[str] | None = None,
    ) -> tuple[int, int, int]:
        """Validate, approve, and run tool calls; return `(executed_web, skipped_dup, skipped_cap)`."""
        executed_web = 0
        skipped_dup = 0
        skipped_cap = 0
        prepared: list[tuple[dict[str, Any], str, dict[str, Any] | None, str | None, str, str]] = []
        for tc in tool_calls:
            fn = tc.get("function") or {}
            t_name = str(fn.get("name") or "")
            raw_args = fn.get("arguments") or "{}"
            parsed_args, parse_err = repair_tool_json_args(raw_args)
            if parse_err is not None or parsed_args is None:
                prepared.append((tc, t_name, None, parse_err or "Invalid tool arguments.", f"Tool `{t_name}`", ""))
            else:
                headline, preview = preview_tool_call(t_name, parsed_args, self.cwd)
                prepared.append((tc, t_name, parsed_args, None, headline, preview))

        idx = 0
        while idx < len(prepared):
            tc, t_name, parsed_args, parse_err, headline, preview = prepared[idx]
            if parse_err is not None or parsed_args is None:
                self.console.print(
                    Panel(Text(parse_err or "Invalid arguments", style="err"), title=f"[parse-error] {t_name}", border_style="#E06C75")
                )
                self.messages.append(
                    {"role": "tool", "tool_call_id": tc["id"], "name": t_name, "content": parse_err or "Error: invalid JSON args"}
                )
                idx += 1
                continue

            if guard_msg := self._reserve_web_slot(t_name, parsed_args, web_budget_state, commit=False):
                q_preview = str(parsed_args.get("query") or parsed_args.get("url") or "").strip()
                if len(q_preview) > 56:
                    q_preview = q_preview[:53] + "..."
                if "Duplicate" in guard_msg:
                    skipped_dup += 1
                    self._print_note(f"◇ skipped duplicate {t_name} ({q_preview}) — using retrieved evidence", style="muted")
                else:
                    skipped_cap += 1
                    self._print_note(f"◇ {t_name} cap reached ({q_preview}) — synthesizing answer", style="muted")
                self.messages.append(
                    {"role": "tool", "tool_call_id": tc["id"], "name": t_name, "content": guard_msg}
                )
                idx += 1
                continue

            allowed, deny_reason = await self._request_approval(t_name, parsed_args)
            if not allowed:
                self.console.print(
                    Panel(Text(deny_reason, style="err"), title=f"[denied] {headline}", border_style="#E06C75")
                )
                self.messages.append(
                    {"role": "tool", "tool_call_id": tc["id"], "name": t_name, "content": deny_reason}
                )
                idx += 1
                continue

            self._reserve_web_slot(t_name, parsed_args, web_budget_state, commit=True)
            if t_name in self._WEB_TOOLS:
                executed_web += 1

            if t_name in READ_ONLY_TOOLS:
                batch: list[tuple[dict[str, Any], str, dict[str, Any], str, str]] = [(tc, t_name, parsed_args, headline, preview)]
                j = idx + 1
                while j < len(prepared):
                    ntc, nt_name, nparsed, nerr, nh, npv = prepared[j]
                    if nerr is not None or nparsed is None or nt_name not in READ_ONLY_TOOLS:
                        break
                    if self._reserve_web_slot(nt_name, nparsed, web_budget_state, commit=False) is not None:
                        break
                    if self.policy.check(nt_name, nparsed) == "allow":
                        self._reserve_web_slot(nt_name, nparsed, web_budget_state, commit=True)
                        if nt_name in self._WEB_TOOLS:
                            executed_web += 1
                        batch.append((ntc, nt_name, nparsed, nh, npv))
                        j += 1
                    else:
                        break
                if len(batch) > 1:
                    preview_labels = ", ".join(bh.split()[0] if not bh.startswith("Search") else bh[:32] for _, _, _, bh, _ in batch[:4])
                    self._print_note(f"[{BRAND_NAME}] running {len(batch)} read-only tools in parallel ({preview_labels})...", style="muted")
                    async with self._live_status_ticker(f"running {len(batch)} tools ({preview_labels})"):
                        results: list[ToolResult] = await asyncio.gather(
                            *(
                                execute_tool(
                                    bn,
                                    bargs,
                                    self.cwd,
                                    memory=self.memory,
                                    undo_stack=self.undo_stack,
                                    file_state=self.file_state,
                                    sandbox_mode=self.sandbox_mode,
                                )
                                for _, bn, bargs, _, _ in batch
                            )
                        )
                    parallel_budget = 14_000
                    total_out = sum(len(r.output) for r in results)
                    if total_out > parallel_budget:
                        per_item = max(2_000, parallel_budget // len(batch))
                        trimmed_results: list[ToolResult] = []
                        raw_for_preview: list[str] = []
                        for (btc, bn, _, _, _), r in zip(batch, results):
                            orig_out = r.output
                            raw_for_preview.append(orig_out)
                            if len(orig_out) > per_item:
                                if not hasattr(self, "_turn_tool_raw_by_id"):
                                    self._turn_tool_raw_by_id = {}
                                self._turn_tool_raw_by_id[str(btc.get("id") or "")] = orig_out
                                hr_p = compress_tool_output(bn, orig_out, kb=self.memory.kb, min_chars=per_item // 2, target_chars=per_item)
                                if len(hr_p.text) <= per_item + 180 and hr_p.compressed:
                                    if hr_p.ref_id:
                                        self._turn_raw_outputs[hr_p.ref_id] = hr_p.raw_text
                                        self._turn_ccr_refs.append(hr_p.ref_id)
                                    if hasattr(self, "_last_band") and self._last_band is not None:
                                        self._last_band.headroom_saved_chars += max(0, hr_p.orig_chars - hr_p.new_chars)
                                    trimmed_results.append(ToolResult(ok=r.ok, summary=r.summary, output=hr_p.text))
                                else:
                                    ref_id = hr_p.ref_id or ""
                                    if not ref_id and self.memory.kb is not None and hasattr(self.memory.kb, "put_ccr_blob"):
                                        import hashlib as _hl
                                        dig = _hl.sha256(orig_out.encode("utf-8", errors="replace")).hexdigest()
                                        cand_id = f"ccr:{dig[:10]}"
                                        try:
                                            stored_id = self.memory.kb.put_ccr_blob(cand_id, bn, orig_out, dig)
                                            ref_id = str(stored_id or cand_id)
                                            self._turn_raw_outputs[ref_id] = orig_out
                                            self._turn_ccr_refs.append(ref_id)
                                        except Exception:
                                            ref_id = ""
                                    ref_note = f" | raw={ref_id}" if ref_id else ""
                                    body_trim = orig_out[:per_item]
                                    suffix = f"\n[headroom:trim — trimmed for fast prefill{ref_note}; read_file start_line/end_line]"
                                    out_trim = body_trim + suffix
                                    if hasattr(self, "_last_band") and self._last_band is not None:
                                        self._last_band.headroom_saved_chars += max(0, len(orig_out) - len(out_trim))
                                    trimmed_results.append(ToolResult(ok=r.ok, summary=r.summary, output=out_trim))
                            else:
                                trimmed_results.append(r)
                        results = trimmed_results
                        for (btc, bt_name, _, bh, bp), result, orig_prev in zip(batch, results, raw_for_preview):
                            self._emit_tool_result(btc, bt_name, bh, bp, result, preview_raw=orig_prev)
                    else:
                        for (btc, bt_name, _, bh, bp), result in zip(batch, results):
                            self._emit_tool_result(btc, bt_name, bh, bp, result)
                    idx = j
                    continue
                result = await self._run_foreground_tool_live(t_name, parsed_args, headline, preview)
                self._emit_tool_result(tc, t_name, headline, preview, result)
                idx += 1
                continue

            result = await self._run_foreground_tool_live(t_name, parsed_args, headline, preview)
            p_raw = str(parsed_args.get("path") or "")
            already_streamed = bool(
                streamed_file_tools
                and t_name in _FILE_STREAM_TOOLS
                and (t_name in streamed_file_tools or (p_raw and p_raw in streamed_file_tools))
            )
            self._emit_tool_result(tc, t_name, headline, preview, result, streamed_live=already_streamed)
            idx += 1
        return executed_web, skipped_dup, skipped_cap

    def _emit_tool_result(
        self,
        tc: dict[str, Any],
        t_name: str,
        headline: str,
        preview: str,
        result: ToolResult,
        *,
        streamed_live: bool = False,
        preview_raw: str | None = None,
    ) -> None:
        border = "#98C379" if result.ok else "#E06C75"
        disp_output = preview_raw if preview_raw is not None else result.output
        rendered: Text | None = None
        if t_name in ("web_search", "web_research") and result.ok:
            rendered = _format_web_tool_preview(disp_output)
        if rendered is None:
            if streamed_live and result.ok and t_name in _FILE_STREAM_TOOLS:
                # File body/edits already streamed continuously line-by-line above; keep confirmation crisp.
                rendered = Text(disp_output, style="ok")
            else:
                short_out = disp_output if len(disp_output) <= 1000 else disp_output[:1000] + "\n..."
                preview_txt = f"{preview}\n\n{short_out}".strip() if preview else short_out
                rendered = _format_diff_text(preview_txt)
        self.console.print(Panel(rendered, title=f"[{result.summary}] {headline}", border_style=border))
        self._emit_gui(
            "tool_result",
            id=str(tc.get("id") or ""),
            name=t_name,
            summary=result.summary,
            headline=headline,
            ok=bool(result.ok),
            preview=preview[:1500] if preview else "",
            output=(disp_output[:8000] if disp_output else ""),
        )
        tc_id = str(tc.get("id") or "")
        if not hasattr(self, "_turn_tool_raw_by_id"):
            self._turn_tool_raw_by_id: dict[str, str] = {}
        if tc_id and tc_id not in self._turn_tool_raw_by_id:
            self._turn_tool_raw_by_id[tc_id] = result.output
        hr = compress_tool_output(t_name, result.output, kb=self.memory.kb)
        if not hasattr(self, "_turn_tool_sizes"):
            self._turn_tool_sizes = []
        self._turn_tool_sizes.append(
            {
                "name": t_name,
                "raw_chars": hr.orig_chars,
                "prompt_chars": hr.new_chars,
                "compressed": bool(hr.compressed),
                "ref_id": hr.ref_id,
            }
        )
        if hr.compressed:
            if hr.ref_id:
                self._turn_raw_outputs[hr.ref_id] = hr.raw_text
                self._turn_ccr_refs.append(hr.ref_id)
            if hasattr(self, "_last_band") and self._last_band is not None:
                self._last_band.headroom_saved_chars += max(0, hr.orig_chars - hr.new_chars)
        msg_content = hr.text
        if (
            not result.ok
            and t_name in ("run_command", "run_checks")
            and not result.output.lstrip().startswith("[preflight:")
        ):
            receipt_ref = hr.ref_id
            if (
                not receipt_ref
                and len(result.output) >= 500
                and self.memory.kb is not None
                and hasattr(self.memory.kb, "put_ccr_blob")
            ):
                import hashlib as _hl

                dig = _hl.sha256(result.output.encode("utf-8", errors="replace")).hexdigest()
                cand_ref = f"ccr:{dig[:10]}"
                try:
                    stored = self.memory.kb.put_ccr_blob(cand_ref, t_name, result.output, dig)
                    receipt_ref = str(stored or cand_ref)
                    self._turn_raw_outputs[receipt_ref] = result.output
                    self._turn_ccr_refs.append(receipt_ref)
                except Exception:
                    receipt_ref = None
            receipt = build_error_receipt(t_name, result.output, ref_id=receipt_ref)
            msg_content = f"{format_error_receipt(receipt)}\n{hr.text}"
        self.messages.append(
            {"role": "tool", "tool_call_id": tc["id"], "name": t_name, "content": msg_content}
        )

    async def _draft_workflow_plan(
        self,
        req_messages: list[dict[str, Any]],
        *,
        detailed: bool = False,
    ) -> str | None:
        """Draft a fast dependency-ordered workflow plan using already-warmed prompt KV cache."""
        plan_prompt = (
            "Output ONLY a crisp numbered 4-8 step dependency-ordered engineering plan (<= 130 words, no prose) "
            "covering: toolchain check / local user-space install if missing, data models, core logic & UI, "
            "wiring, and build/test verification."
            if detailed
            else "Output ONLY a crisp numbered 2-4 step workflow draft (<= 65 words total, no prose) "
            "to complete the request cleanly."
        )
        plan_msgs = [
            *req_messages,
            {"role": "user", "content": plan_prompt},
        ]
        t0 = time.perf_counter()
        chunks: list[str] = []
        try:
            async with self._live_status_ticker(f"{BRAND_NAME} drafting workflow plan"):
                async with self.governor.inference_lock:
                    async with contextlib.aclosing(
                        self.client.stream_chat(
                            model=self._active_model(),
                            messages=plan_msgs,
                            thinking_level="off",
                            tools=None,
                            max_tokens=240 if detailed else 140,
                            temperature=0.2,
                        )
                    ) as stream:
                        async for ev in stream:
                            if ev.kind == "content":
                                chunks.append(ev.text)
        except Exception:
            return None
        plan_txt = normalize_markdown_reply("".join(chunks).strip())
        if not plan_txt:
            return None
        dt = time.perf_counter() - t0
        self.console.print(
            Panel(
                Text(plan_txt, style="#d0d0d8"),
                title=f"{BRAND_NAME} · Workflow Draft ({dt:.1f}s -> executing fast)",
                border_style=ACCENT_HEX,
            )
        )
        return plan_txt

    def _print_gate_telemetry(self, gate: dict[str, Any] | None) -> None:
        if not gate or not gate.get("head_loaded"):
            return
        ans = gate.get("answers") or {}
        lane = ans.get("route_lane") or {}
        think = ans.get("think_effort") or {}
        plan = ans.get("needs_plan") or {}
        head_ms = float(gate.get("head_ms") or 0.0)
        if lane.get("abstain"):
            msg = f"◇ gate ({head_ms:.3f} ms): review (abstain)"
        else:
            conf_pct = int(round(100.0 * float(lane.get("confidence") or 0.0)))
            think_str = str(think.get("choice", "?"))
            if self.thinking_level != "auto":
                think_str += f" (override: {self.thinking_level})"
            msg = (
                f"◇ gate ({head_ms:.3f} ms): lane={lane.get('choice', '?')} ({conf_pct}%)"
                f" · think={think_str} · plan={plan.get('choice', '?')}"
            )
        self._print_note(msg, style="muted")

    async def run_agent_turn(self) -> None:
        """Stream one user turn (including up to 10 chained tool calls) directly into stdout."""
        await self._cancel_prefix_warm()
        if not self.configured_model and not self.status.model_id:
            await self.poll_server()

        active_tools = get_tool_schemas(self.unlocked_tool_groups) if self.policy.tools_enabled else None

        total_chars = sum(len(json.dumps(m, default=str)) for m in self.messages)
        # Keep history strictly append-only across normal turns: KV/SSM buffers are pre-allocated
        # for the full 64K context, so pruning middle messages at 13K tokens saves ~0 RAM while
        # triggering full 100s+ DeltaNet re-prefills. Only archive/prune near the real ctx limit.
        approaching_ctx = total_chars >= 180_000 or self.last_prompt_tokens >= 44_000
        if approaching_ctx:
            self.messages, n_offloaded = offload_older_turns_to_nvme(self.messages, self.memory, keep_user_turns=4)
            if n_offloaded:
                self._reset_session_prefix()
                self._print_note(
                    f"[{BRAND_NAME}] archived {n_offloaded} older turn(s) to NVMe (`kb.db`, approaching 64K context).",
                    style="muted",
                )
                total_chars = sum(len(json.dumps(m, default=str)) for m in self.messages)

        load_snap = sample_system_load()
        load_budget = self.governor.current_budget(load_snap)
        if approaching_ctx and total_chars >= 180_000:
            self.messages, n_pruned = prune_stale_tool_outputs(
                self.messages, keep_last_tools=2, min_chars_to_prune=700
            )
            if n_pruned:
                self._reset_session_prefix()
                self.governor.stats.pruned_tool_msgs += n_pruned
                self._print_note(
                    f"[{BRAND_NAME}] pruned {n_pruned} stale tool output(s) (approaching 64K context).",
                    style="muted",
                )
                total_chars = sum(len(json.dumps(m, default=str)) for m in self.messages)
            if total_chars > 180_000 and len(self.messages) > 6:
                self.messages = compact_history(self.messages, keep_last=4)
                self._reset_session_prefix()
                self.governor.stats.compactions += 1
                self._print_note(f"[{BRAND_NAME}] auto-compacted older context (approaching 64K context).", style="muted")

        live_date = current_datetime_context()
        live_cwd = str(self.cwd)
        mem_note = self.memory.build_context_note(cwd=self.cwd)
        if self._session_prefix_note is None:
            self._session_prefix_note = mem_note
            self._session_prefix_date = live_date
            self._session_prefix_cwd = live_cwd
            self._last_ctx_update_sig = f"{live_cwd}|{live_date}|{mem_note}"
        else:
            cur_sig = f"{live_cwd}|{live_date}|{mem_note}"
            if cur_sig != self._last_ctx_update_sig:
                deltas: list[str] = []
                if live_cwd != self._session_prefix_cwd:
                    deltas.append(f"cwd: {live_cwd}")
                if live_date != self._session_prefix_date:
                    deltas.append(f"today: {live_date}")
                if mem_note != self._session_prefix_note and mem_note:
                    deltas.append(f"memory: {mem_note}")
                if deltas and self.messages and self.messages[-1].get("role") == "user":
                    # Append context drift to the new user turn instead of mutating messages[0]/history[0].
                    note_txt = f"[context update: {' | '.join(deltas)}]"
                    last_m = self.messages[-1]
                    if isinstance(last_m.get("content"), str):
                        last_m["content"] = f"{note_txt}\n{last_m['content']}"
                    elif isinstance(last_m.get("content"), list):
                        last_m["content"] = [{"type": "text", "text": note_txt}, *last_m["content"]]
                self._last_ctx_update_sig = cur_sig
        prefix_cwd = Path(self._session_prefix_cwd or live_cwd)
        prefix_date = self._session_prefix_date or live_date
        prefix_mem_note = self._session_prefix_note or ""
        web_budget_state: dict[str, Any] = {"used": 0, "seen": set(), "max_calls": 6}
        turn_tool_outputs: list[tuple[str, bool, str]] = []
        self._turn_raw_outputs = {}
        self._turn_tool_raw_by_id = {}
        self._turn_tool_sizes = []
        self._turn_ccr_refs = []
        cutoff_retried = False
        code_verified_retried = False
        gates_verified_retried = False
        empty_synth_count = 0
        one_shot_deep = self._one_shot_deep
        self._one_shot_deep = False
        one_shot_tdd = self._one_shot_tdd
        self._one_shot_tdd = False
        code_repair_attempts = 0
        max_code_repairs = 2
        failed_check_info: tuple[str, str] | None = None
        conf_retries = 0
        max_conf_retries = 3
        da_retried = False
        goldfish_ran = False
        phase_guard = PhaseGuard(
            active=(self.workspace.mode in ("project", "scratch") and self.policy.tools_enabled and not _PURE_GREETING_RE.match(
                str(self.messages[-1].get("content") or "").strip() if self.messages and isinstance(self.messages[-1].get("content"), str) else ""
            ))
        )
        band = TurnBandTracker()
        self._last_band: TurnBandTracker | None = band
        locked_gates = load_gates(self.cwd) if phase_guard.active else []
        plan_active = False
        step_tracker: WorkflowStepTracker | None = None
        force_no_tools = False
        hard_drop_tools = False
        dup_web_streak = 0
        cmd_error_streak = 0
        same_target_streak = 0
        last_cmd_target = ""
        delivery_ok_count = 0
        last_delivery_cmd = ""
        seen_batch_sigs: set[str] = set()
        edited_files: list[str] = []
        passed_check_cmd: str | None = None
        turn_start_t = time.perf_counter()

        last_user_plain = next(
            (
                str(m.get("content") or "")
                for m in reversed(self.messages)
                if m.get("role") == "user" and isinstance(m.get("content"), str)
            ),
            "",
        )
        autonomous_turn = is_autonomous_request(last_user_plain)
        planning_only_turn = (not autonomous_turn) and is_planning_discussion_request(last_user_plain)
        detailed_plan_turn = autonomous_turn or is_huge_project_request(last_user_plain)
        execution_retried = False
        autonomy_nudge_used = False
        max_steps = 48 if autonomous_turn else 20
        tools_drop_at = 42 if autonomous_turn else 16
        step_pause_at = 40 if autonomous_turn else 14
        prev_autonomous_local = bool(getattr(self.policy, "autonomous_local", False))
        if autonomous_turn and self.policy.mode in (PermissionMode.AUTO_EDIT, PermissionMode.YOLO):
            self.policy.autonomous_local = True
        try:
            # Option B: evaluate <0.1ms calibrated head on Baymax's 35B hidden state before pass 1.
            init_req = build_request_messages(
                prefix_cwd,
                self.messages,
                tools_enabled=self.policy.tools_enabled,
                memory_note=prefix_mem_note,
                current_date=prefix_date,
            )
            gate: dict[str, Any] | None = None
            if self.status.online and self.engine_kind == "baymax" and self.messages:
                async with self._live_status_ticker(f"{BRAND_NAME} reading prompt"):
                    async with self.governor.inference_lock:
                        gate = await self.client.eval_baymax_gate(
                            init_req,
                            model=self._active_model(),
                            tools=active_tools,
                        )
                self._print_gate_telemetry(gate)

            briefed_dirs: set[Path] = set()
            if self.policy.tools_enabled and last_user_plain:
                mentioned_dirs = _extract_prompt_directories(last_user_plain, self.cwd)
                for mdir in mentioned_dirs:
                    try:
                        async with self._live_status_ticker(f"{BRAND_NAME} inspecting {mdir.name}/"):
                            brief = await asyncio.to_thread(_build_folder_briefing, mdir, self.memory.kb, query=last_user_plain)
                    except Exception:
                        continue
                    if brief:
                        self.messages.append({"role": "user", "content": f"[Referenced folder briefing: {mdir}]\n{brief}"})
                        briefed_dirs.add(mdir.resolve())

            is_repo_root = (self.cwd / ".git").is_dir() or (self.cwd / "pyproject.toml").is_file() or (self.cwd / "src").is_dir()
            lane_choice = str((((gate or {}).get("answers") or {}).get("route_lane") or {}).get("choice") or "")
            wants_map_hint = bool(
                self.policy.tools_enabled
                and self.workspace.mode != "system"
                and is_repo_root
                and self.cwd.resolve() not in briefed_dirs
                and last_user_plain
                and (
                    lane_choice in ("workspace", "plan_workflow")
                    or any(k in last_user_plain.lower() for k in ("edit", "fix", "refactor", "bug", "test", "implement", "src/", "function"))
                )
            )
            if wants_map_hint:
                try:
                    rm = await asyncio.to_thread(self.memory.kb.repo_map, self.cwd, query=last_user_plain, max_files=8, max_chars=800, auto_index=False)
                    map_txt = str(rm.get("map") or "").strip() if isinstance(rm, dict) else ""
                    if int(rm.get("files_mapped") or 0) > 0 and map_txt:
                        self.messages.append({"role": "user", "content": f"[Workspace repo_map AST hint]\n{map_txt}"})
                except Exception:
                    pass

            if planning_only_turn:
                self._print_note(f"◇ {BRAND_NAME} planning turn -> read-only until you approve the plan", style="muted")
                self.messages.append(
                    {
                        "role": "user",
                        "content": (
                            "[PLANNING TURN (normal mode, NOT `/auto`): The user is planning or asking for a recommendation. "
                            "Do NOT write, edit, scaffold files, or run mutating commands yet. Read-only inspection is fine. "
                            "Give a grounded recommendation, a crisp ordered implementation plan, and any genuine open choices, "
                            "then ask if the plan looks good before building (or mention `/auto` for hands-free execution).]"
                        ),
                    }
                )
            elif should_draft_plan(self.plan_mode, self.messages, gate):
                plan_txt = await self._draft_workflow_plan(init_req, detailed=detailed_plan_turn)
                if plan_txt:
                    step_tracker = WorkflowStepTracker.from_plan_text(plan_txt)
                    self.messages.append({"role": "assistant", "content": f"[Workflow Draft]\n{plan_txt}"})
                    exec_hint = step_tracker.summary_prompt() or (
                        "Execute the workflow plan step-by-step now using tools where needed and report cleanly."
                    )
                    if autonomous_turn:
                        exec_hint += (
                            "\n[AUTONOMOUS MODE: Do NOT pause between milestones or ask permission. "
                            "If a tool is missing globally or `dnf` needs root, install it locally in user space "
                            "(`~/.local/opt/`, `.venv/`, or project wrapper) and keep building until verified.]"
                        )
                    self.messages.append({"role": "user", "content": exec_hint})
                    plan_active = True

            for _step in range(max_steps):
                band.steps = _step + 1
                if self.policy.tools_enabled:
                    active_tools = get_tool_schemas(self.unlocked_tool_groups)
                req_messages = build_request_messages(
                    prefix_cwd,
                    self.messages,
                    tools_enabled=self.policy.tools_enabled,
                    memory_note=prefix_mem_note,
                    current_date=prefix_date,
                )
                eff_thinking, soft_char_cap, think_label = resolve_gate_thinking(
                    self.thinking_level,
                    req_messages,
                    step=_step,
                    gate=gate,
                    plan_active=plan_active,
                )
                # Preserve active_tools on normal & soft-synthesis steps so token-0 `# Tools` prompt prefix
                # stays constant (preventing full multi-minute DeltaNet/KV re-prefill!); only drop tools as a last resort.
                if not self.policy.tools_enabled or hard_drop_tools or _step >= tools_drop_at:
                    step_tools = None
                else:
                    step_tools = active_tools

                if force_no_tools or hard_drop_tools:
                    eff_thinking = "off"
                    soft_char_cap = None
                    think_label = "off"
                else:
                    clamped_think = self.governor.clamp_thinking(eff_thinking, load_budget)
                    if clamped_think != eff_thinking:
                        eff_thinking = clamped_think
                        if soft_char_cap is None:
                            soft_char_cap = {"off": None, "low": 2400, "medium": 4800, "high": 7200}.get(eff_thinking)
                        think_label = f"{eff_thinking} (load:{load_budget.pressure})"

                defer_stream = (
                    self.policy.tools_enabled
                    and not force_no_tools
                    and not hard_drop_tools
                    and (
                        (_step == 0 and should_buffer_for_confidence(last_user_plain, gate) and web_budget_state["used"] == 0 and not cutoff_retried)
                        or (
                            web_budget_state["used"] > 0
                            and conf_retries < max_conf_retries
                            and web_budget_state["used"] < web_budget_state["max_calls"]
                        )
                    )
                )
                reasoning_buf = ""
                content_buf = ""
                tool_calls: list[dict[str, Any]] = []
                usage: dict[str, int] = {}
                timings: dict[str, Any] = {}
                first_tok_t: float | None = None
                t0 = time.perf_counter()

                # Retry once with thinking=off if auto/low/medium exceeds soft thinking budget.
                for _attempt in range(2):
                    reasoning_buf = ""
                    content_buf = ""
                    tool_calls = []
                    usage = {}
                    timings = {}
                    t0 = time.perf_counter()
                    first_tok_t = None
                    last_tok_t: float | None = None
                    in_think = False
                    think_at_col0 = True
                    in_content = False
                    status_line_active = False
                    last_status_t = 0.0
                    pending_think: list[str] = []
                    pending_content_tail = ""
                    last_flush_t = t0
                    think_overflow = False

                    stream_out = self.console.file
                    is_tty = bool(getattr(stream_out, "isatty", lambda: False)())
                    term_w = max(56, min(100, int(getattr(self.console, "width", 84) or 84)))
                    md_stream = TerminalMarkdownStream(
                        stream_out.write,
                        is_tty=is_tty,
                        width=term_w,
                    )
                    live_tool = _LiveToolStreamRenderer(stream_out, is_tty=is_tty, width=term_w, turn_t0=t0)
                    last_ev_t = t0

                    def _flush_think(force: bool = False) -> None:
                        nonlocal last_flush_t
                        if not pending_think:
                            return
                        now = time.perf_counter()
                        if force or now - last_flush_t >= 0.016 or "\n" in pending_think[-1]:
                            stream_out.write("".join(pending_think))
                            pending_think.clear()
                            stream_out.flush()
                            last_flush_t = now

                    def _clear_status_line() -> None:
                        nonlocal status_line_active
                        if status_line_active and is_tty:
                            stream_out.write("\r\033[K")
                            stream_out.flush()
                            status_line_active = False

                    est_prompt_tok = max(1, sum(len(json.dumps(m, default=str)) for m in req_messages) // 4)
                    if _step > 0 and not (force_no_tools or hard_drop_tools):
                        wait_msg = f"◇ {BRAND_NAME} reading tool output (~{est_prompt_tok} tok · next: {think_label})..."
                    elif eff_thinking != "off":
                        wait_msg = f"◇ {BRAND_NAME} reading prompt (~{est_prompt_tok} tok · next: {think_label})..."
                    elif defer_stream:
                        wait_msg = f"◇ {BRAND_NAME} drafting & verifying response (~{est_prompt_tok} tok)..."
                    elif force_no_tools or hard_drop_tools:
                        wait_msg = f"◇ {BRAND_NAME} synthesizing response (~{est_prompt_tok} tok)..."
                    else:
                        wait_msg = f"◇ {BRAND_NAME} reading prompt (~{est_prompt_tok} tok)..."
                    if wait_msg:
                        if is_tty:
                            stream_out.write(f"\033[38;2;140;140;152m{wait_msg} (Ctrl+C to stop)\033[0m")
                            stream_out.flush()
                            status_line_active = True
                        elif eff_thinking != "off":
                            self.console.print(Text(wait_msg, style="muted"))

                    async def _prefill_heartbeat() -> None:
                        nonlocal status_line_active
                        if not is_tty:
                            return
                        while not in_content:
                            await asyncio.sleep(0.5)
                            if in_content:
                                break
                            now_hb = time.perf_counter()
                            el_s = now_hb - t0
                            if live_tool.has_streamed_body():
                                continue
                            if in_think and self.show_thinking:
                                if not think_at_col0 or (now_hb - last_ev_t < 2.0):
                                    continue
                                hb_msg = f"◇ {BRAND_NAME} thinking paused... ({el_s:.0f}s · Ctrl+C to stop)"
                            elif in_think and not self.show_thinking:
                                hb_msg = f"  │ thinking ({len(reasoning_buf)} chars · {el_s:.1f}s · Ctrl+O show · Ctrl+C stop)"
                            elif defer_stream and content_buf:
                                hb_msg = f"  ◇ verifying response ({len(content_buf)}/180 chars · {el_s:.0f}s · Ctrl+C stop)..."
                            elif live_tool.active:
                                if now_hb - last_ev_t < 1.2:
                                    continue
                                hb_msg = f"  ◇ preparing tool call... ({el_s:.0f}s · Ctrl+C to stop)"
                            elif first_tok_t is not None:
                                if now_hb - last_ev_t < 1.2:
                                    continue
                                hb_msg = f"◇ {BRAND_NAME} preparing tool call... ({el_s:.0f}s · Ctrl+C to stop)"
                            else:
                                hb_msg = f"{wait_msg} ({el_s:.0f}s · Ctrl+C to stop)"
                            stream_out.write(f"\r\033[K\033[38;2;140;140;152m{hb_msg}\033[0m")
                            stream_out.flush()
                            status_line_active = True

                    eff_temp = resolve_adaptive_temperature(
                        last_user_plain,
                        explicit_temp=self.temperature,
                        step=_step,
                        gate=gate,
                        plan_active=plan_active,
                    )
                    hb_task: asyncio.Task[None] | None = asyncio.create_task(_prefill_heartbeat()) if is_tty else None
                    try:
                        async with self.governor.inference_lock:
                            async with contextlib.aclosing(
                                self.client.stream_chat(
                                    model=self._active_model(),
                                    messages=req_messages,
                                    thinking_level=eff_thinking,
                                    tools=step_tools,
                                    temperature=eff_temp,
                                    max_tokens=load_budget.default_max_tokens,
                                )
                            ) as stream:
                                async for ev in stream:
                                    now_ev = time.perf_counter()
                                    last_ev_t = now_ev
                                    if ev.kind == "tool_delta":
                                        if first_tok_t is None:
                                            first_tok_t = now_ev
                                        last_tok_t = now_ev
                                        if in_think:
                                            _flush_think(force=True)
                                            in_think = False
                                            if is_tty:
                                                stream_out.write("\033[0m")
                                            if not reasoning_buf.endswith("\n"):
                                                stream_out.write("\n")
                                            stream_out.flush()
                                        else:
                                            _clear_status_line()
                                        live_tool.feed(ev, now=now_ev)
                                        self._emit_gui(
                                            "tool_delta",
                                            name=ev.text,
                                            index=int((ev.timings or {}).get("index") or 0),
                                            path=str((ev.timings or {}).get("path") or ""),
                                            arg_key=str((ev.timings or {}).get("arg_key") or ""),
                                            chunk=str((ev.timings or {}).get("chunk") or ""),
                                            state=str((ev.timings or {}).get("state") or "writing"),
                                            chars=int((ev.usage or {}).get("chars") or 0),
                                            lines=int((ev.usage or {}).get("lines") or 0),
                                        )
                                        continue
                                    if ev.kind == "reasoning":
                                        if first_tok_t is None:
                                            first_tok_t = now_ev
                                        last_tok_t = now_ev
                                        reasoning_buf += ev.text
                                        self._emit_gui("reasoning_delta", text=ev.text)
                                        if (
                                            _attempt == 0
                                            and soft_char_cap is not None
                                            and not content_buf
                                            and not tool_calls
                                            and len(reasoning_buf) > soft_char_cap
                                        ):
                                            think_overflow = True
                                            break
                                        if self.show_thinking:
                                            had_status = status_line_active
                                            _clear_status_line()
                                            if not in_think:
                                                in_think = True
                                                if is_tty:
                                                    pending_think.append("\033[38;2;216;180;152;3m")
                                            elif had_status and is_tty:
                                                pending_think.append("\033[38;2;216;180;152;3m")
                                            pending_think.append(ev.text)
                                            think_at_col0 = ev.text.endswith("\n")
                                            _flush_think()
                                        elif is_tty:
                                            now = time.perf_counter()
                                            if now - last_status_t >= 0.15:
                                                last_status_t = now
                                                elapsed_s = now - t0
                                                stream_out.write(
                                                    f"\r\033[K\033[38;2;140;140;152m  │ thinking ({len(reasoning_buf)} chars · {elapsed_s:.1f}s · Ctrl+O show · Ctrl+C stop)\033[0m"
                                                )
                                                stream_out.flush()
                                                status_line_active = True
                                        elif not status_line_active:
                                            status_line_active = True
                                            self.console.print(Text("  │ reasoning hidden (/think-view or Ctrl+O)", style="muted"))

                                    elif ev.kind == "content":
                                        if first_tok_t is None:
                                            first_tok_t = now_ev
                                        last_tok_t = now_ev
                                        if live_tool.active:
                                            live_tool.finish()
                                        if in_think:
                                            _flush_think(force=True)
                                            in_think = False
                                            if is_tty:
                                                stream_out.write("\033[0m")
                                            if not reasoning_buf.endswith("\n"):
                                                stream_out.write("\n")
                                            stream_out.write("\n")
                                            stream_out.flush()
                                        else:
                                            _clear_status_line()
                                        content_buf += ev.text
                                        if not defer_stream:
                                            self._emit_gui("content_delta", text=ev.text)
                                        # Bounded confidence lookahead: hold at most ~180 chars when checking for
                                        # stale-cutoff excuses/tool tags; once grounded prose clears that threshold,
                                        # release and stream every subsequent token live instead of dumping at EOF.
                                        if defer_stream:
                                            _dodge = (
                                                web_budget_state["used"] > 0
                                                and any(
                                                    k in content_buf.lower()
                                                    for k in ("unable to", "could not find", "no information available", "cannot verify")
                                                )
                                            )
                                            if len(content_buf) >= 180 and not is_stale_cutoff_reply(last_user_plain, content_buf) and not _dodge:
                                                _clear_status_line()
                                                safe_txt, pending_content_tail = split_safe_stream_chunk(content_buf)
                                                defer_stream = False
                                                if safe_txt:
                                                    if not in_content:
                                                        in_content = True
                                                        self.console.print(Text(f"◆ {BRAND_NAME}", style="brand"))
                                                    md_stream.feed(safe_txt)
                                                    stream_out.flush()
                                                    self._emit_gui("content_delta", text=content_buf)
                                            elif is_tty:
                                                now = time.perf_counter()
                                                if now - last_status_t >= 0.15:
                                                    last_status_t = now
                                                    stream_out.write(
                                                        f"\r\033[K\033[38;2;140;140;152m  ◇ verifying prefix ({len(content_buf)}/180 chars)...\033[0m"
                                                    )
                                                    stream_out.flush()
                                                    status_line_active = True
                                        else:
                                            safe_txt, pending_content_tail = split_safe_stream_chunk(pending_content_tail + ev.text)
                                            if safe_txt:
                                                if not in_content:
                                                    in_content = True
                                                    self.console.print(Text(f"◆ {BRAND_NAME}", style="brand"))
                                                md_stream.feed(safe_txt)
                                                stream_out.flush()

                                    elif ev.kind == "tool_calls":
                                        tool_calls = ev.tool_calls
                                    elif ev.kind == "usage":
                                        if ev.usage:
                                            usage.update(ev.usage)
                                        if ev.timings:
                                            timings.update(ev.timings)
                    finally:
                        if hb_task is not None:
                            hb_task.cancel()
                            with contextlib.suppress(asyncio.CancelledError):
                                await hb_task
                        _flush_think(force=True)
                        _clear_status_line()
                        live_tool.finish()
                        if pending_content_tail and not defer_stream:
                            flushed_tail, _ = recover_tool_calls_from_text(pending_content_tail)
                            if flushed_tail:
                                if not in_content:
                                    in_content = True
                                    self.console.print(Text(f"◆ {BRAND_NAME}", style="brand"))
                                md_stream.feed(flushed_tail)
                        if in_think and is_tty:
                            stream_out.write("\033[0m")
                        if in_content:
                            md_stream.finish()
                            stream_out.flush()
                        elif in_think and reasoning_buf and not reasoning_buf.endswith("\n"):
                            stream_out.write("\n")
                            stream_out.flush()

                    if think_overflow:
                        self._print_note(
                            f"\n◇ {BRAND_NAME} thinking budget reached ({len(reasoning_buf)} chars); finalizing from draft...",
                            style="muted",
                        )
                        tail_think = " ".join(reasoning_buf[-1800:].split())
                        if tail_think:
                            req_messages = list(req_messages) + [
                                {
                                    "role": "user",
                                    "content": f"[Internal thinking summary so far: {tail_think}]\nDeliver the final answer or next tool call now.",
                                }
                            ]
                        eff_thinking = "off"
                        soft_char_cap = None
                        think_label = "off"
                        continue
                    break

                if not tool_calls and content_buf:
                    cleaned_content, recovered_calls = recover_tool_calls_from_text(content_buf)
                    content_buf = cleaned_content
                    if recovered_calls and step_tools and not force_no_tools:
                        tool_calls = recovered_calls

                if (force_no_tools or hard_drop_tools) and tool_calls:
                    # Soft no-tools synthesis keeps `# Tools` in system prompt for 100% KV/SSM cache reuse;
                    # discard any tool call emitted anyway (and drop schema only if prose was empty).
                    tool_calls = []

                # Keep raw `content_buf` verbatim in `self.messages`: rewriting `**Title**` -> `## Title`
                # or closing fences mutates past assistant tokens and breaks DeltaNet prefix memcmp.
                # `TerminalMarkdownStream` already promotes standalone bold headings at render time.

                if not tool_calls and not content_buf.strip() and empty_synth_count < 2:
                    empty_synth_count += 1
                    # Keep `# Tools` in token-0 on retry 1 after a normal step so the KV/DeltaNet
                    # prefix stays 100% warm; drop tool schemas immediately if a soft no-tools
                    # synthesis step already produced empty prose, or on retry 2.
                    if force_no_tools or empty_synth_count >= 2:
                        hard_drop_tools = True
                    force_no_tools = True
                    if reasoning_buf:
                        self.messages.append(
                            {"role": "assistant", "content": "[continuing synthesis]", "reasoning_content": reasoning_buf}
                        )
                    self.messages.append(
                        {
                            "role": "user",
                            "content": (
                                "[Your previous step produced no usable tool call or answer text (check XML tag formatting). "
                                "Write your concise final status response cleanly now without any tool_call tags.]"
                            ),
                        }
                    )
                    continue

                if (
                    not tool_calls
                    and not execution_retried
                    and not force_no_tools
                    and self.policy.tools_enabled
                    and not turn_tool_outputs
                    and is_action_build_request(last_user_plain)
                ):
                    execution_retried = True
                    self._print_note(f"◇ {BRAND_NAME} executing task directly via tools...", style=ACCENT_HEX)
                    if content_buf.strip():
                        self.messages.append({"role": "assistant", "content": content_buf.strip()})
                    self.messages.append(
                        {
                            "role": "user",
                            "content": (
                                "[ACTION REQUIRED: You wrote prose/plans without executing any tool. "
                                "Start building/checking/installing now using tools (`load_tools` if needed, then "
                                "`run_command`/`write_file`/`edit_file`). If a tool isn't installed globally, install it "
                                "locally in `~/.local/opt/`, `.venv/`, or project space and keep going. Do NOT output "
                                "a fake 'Final Deliverable' or ask permission to start.]"
                            ),
                        }
                    )
                    continue

                if (
                    not tool_calls
                    and autonomous_turn
                    and not autonomy_nudge_used
                    and not force_no_tools
                    and self.policy.tools_enabled
                    and content_buf.strip()
                    and re.search(
                        r"(?:please confirm|choose the next step|questions for you|should i (?:proceed|continue|install|download))",
                        content_buf,
                        re.IGNORECASE,
                    )
                ):
                    autonomy_nudge_used = True
                    self._print_note(f"◇ {BRAND_NAME} autonomous mode -> continuing without asking...", style=ACCENT_HEX)
                    self.messages.append({"role": "assistant", "content": content_buf.strip()})
                    self.messages.append(
                        {
                            "role": "user",
                            "content": (
                                "[AUTONOMOUS CONTINUATION: Do NOT stop to ask 'Questions for You' or 'Please confirm'. "
                                "Make sensible engineering choices yourself, install any missing tool locally in user space "
                                "(`~/.local/opt/` + `~/.local/bin/`, `.venv/`, or project wrapper), and continue executing "
                                "until the project is built and verified or you hit a hard blocker that requires root/hardware/credentials.]"
                            ),
                        }
                    )
                    continue

                conf = (
                    assess_turn_confidence(
                        last_user_plain,
                        content_buf,
                        gate=gate,
                        tool_outputs=turn_tool_outputs,
                        web_used=web_budget_state["used"],
                        edited_files=edited_files,
                        passed_check_cmd=passed_check_cmd,
                        workspace_root=self.cwd,
                    )
                    if not tool_calls
                    else None
                )

                if conf is not None and self.policy.tools_enabled and not force_no_tools:
                    if conf.action == "verify_code" and not code_verified_retried and failed_check_info is None:
                        code_verified_retried = True
                        self._print_note(
                            f"◇ confidence {int(conf.score * 100)}% ({conf.reason}) -> running grounded verification...",
                            style=ACCENT_HEX,
                        )
                        self.messages.append(
                            {
                                "role": "user",
                                "content": (
                                    f"[Code grounding gate ({conf.reason}): verify edits/paths using `run_checks` or `read_file` "
                                    "before declaring completion.]"
                                ),
                            }
                        )
                        continue
                    if (
                        conf.action == "force_web_verify"
                        and not cutoff_retried
                        and web_budget_state["used"] == 0
                    ):
                        cutoff_retried = True
                        self._print_note(
                            f"◇ confidence {int(conf.score * 100)}% ({conf.reason}) -> verifying via web_research ({conf.suggested_category})...",
                            style=ACCENT_HEX,
                        )
                        self.messages.append(
                            {
                                "role": "user",
                                "content": (
                                    f"[Confidence gate ({int(conf.score * 100)}% < 98%): verify live facts before answering. "
                                    f"Distill 2-5 search keywords from the user's request and call `web_research` "
                                    f"(category=\"{conf.suggested_category}\") right now.]"
                                ),
                            }
                        )
                        continue
                    if (
                        conf.action in ("retry_search_query", "deepen_evidence", "synthesize_direct")
                        and conf_retries < max_conf_retries
                    ):
                        # Preserve DeltaNet recurrent/KV prefix on post-web steps to avoid full prompt re-prefill!
                        if web_budget_state["used"] > 0 and (reasoning_buf or content_buf):
                            prev_msg: dict[str, Any] = {
                                "role": "assistant",
                                "content": content_buf or "[continuing verification]",
                            }
                            if reasoning_buf:
                                prev_msg["reasoning_content"] = reasoning_buf
                            self.messages.append(prev_msg)

                        conf_retries += 1
                        if conf.action == "synthesize_direct" or web_budget_state["used"] >= web_budget_state["max_calls"]:
                            force_no_tools = True
                            self._print_note(
                                f"◇ confidence {int(conf.score * 100)}% ({conf.reason}) -> synthesizing final response directly...",
                                style=ACCENT_HEX,
                            )
                            nudge = (
                                "[Write the complete, structured final answer directly now based on the evidence gathered above. "
                                "Do not call any tools; clearly note feasibility constraints or missing data if applicable.]"
                            )
                        elif conf.action == "retry_search_query" and web_budget_state["used"] < web_budget_state["max_calls"]:
                            self._print_note(
                                f"◇ confidence {int(conf.score * 100)}% ({conf.reason}) -> refining web search...",
                                style=ACCENT_HEX,
                            )
                            nudge = (
                                f"[Confidence gate ({int(conf.score * 100)}% < 98%): prior web results lacked matching evidence ({conf.reason}). "
                                f"Run a new `web_search` or `web_research` with distinct keywords (category=\"{conf.suggested_category}\") and verify.]"
                            )
                        else:
                            unread = self._extract_unread_urls(turn_tool_outputs, web_budget_state)
                            self._print_note(
                                f"◇ confidence {int(conf.score * 100)}% ({conf.reason}) -> gathering deeper web evidence toward 98%...",
                                style=ACCENT_HEX,
                            )
                            if unread:
                                nudge = (
                                    f"[Confidence gate ({int(conf.score * 100)}% < 98%): {conf.reason}. "
                                    f"Read one of these unread primary URLs with `fetch_url` or run `web_research` (do NOT repeat old searches): "
                                    + ", ".join(unread)
                                    + ". If online sources cannot answer the core question, say so and finish directly.]"
                                )
                            else:
                                nudge = (
                                    f"[Confidence gate ({int(conf.score * 100)}% < 98%): {conf.reason}. "
                                    f"Use `fetch_url` or `web_research` (category=\"{conf.suggested_category}\") with distinct terms, "
                                    f"or synthesize directly with verified constraints if external sources don't cover this.]"
                                )
                        self.messages.append({"role": "user", "content": nudge})
                        continue

                if defer_stream and content_buf:
                    self.console.print(Text(f"◆ {BRAND_NAME}", style="brand"))
                    md_stream.feed(content_buf)
                    md_stream.finish()
                    stream_out.flush()
                    self._emit_gui("content_delta", text=content_buf)

                elapsed = time.perf_counter() - t0
                if reasoning_buf:
                    self.last_reasoning = reasoning_buf
                if content_buf:
                    self.last_answer = content_buf

                comp_toks = usage.get("completion_tokens")
                prompt_toks = usage.get("prompt_tokens")
                if isinstance(prompt_toks, int) and prompt_toks > 0:
                    self.last_prompt_tokens = prompt_toks
                ttft = (first_tok_t - t0) if first_tok_t else elapsed
                decode_s = max(0.05, elapsed - ttft) if first_tok_t and elapsed > ttft else elapsed
                pred_s = timings.get("predicted_per_second")
                if isinstance(pred_s, (int, float)) and pred_s > 0:
                    decode_tok_s: float | None = float(pred_s)
                else:
                    decode_tok_s = (comp_toks / decode_s) if comp_toks and comp_toks > 1 else None
                if decode_tok_s is not None:
                    self.last_decode_tok_s = decode_tok_s
                    self.last_ttft_s = ttft
                self.governor.stats.record(
                    prompt_tokens=prompt_toks if isinstance(prompt_toks, int) else None,
                    completion_tokens=comp_toks if isinstance(comp_toks, int) else None,
                    ttft_s=ttft,
                    decode_tok_s=decode_tok_s,
                )

                meta_parts = [f"{elapsed:.1f}s", f"TTFT {ttft:.1f}s"]
                if prompt_toks is not None and comp_toks is not None:
                    meta_parts.append(f"in {prompt_toks} / out {comp_toks} tok")
                if decode_tok_s is not None:
                    meta_parts.append(f"decode {decode_tok_s:.1f} tok/s")
                if conf is not None:
                    meta_parts.append(f"conf {int(conf.score * 100)}%")
                if not tool_calls:
                    total_s = (last_tok_t - turn_start_t) if last_tok_t is not None else (time.perf_counter() - turn_start_t)
                    meta_parts.append(f"total {_fmt_duration(total_s)}")
                self.console.print(Text("  " + " · ".join(meta_parts), style="muted"))
                self._emit_gui(
                    "assistant_meta",
                    step=_step,
                    has_tools=bool(tool_calls),
                    text=" · ".join(meta_parts),
                    elapsed_s=round(elapsed, 2),
                    ttft_s=round(ttft, 2),
                    total_s=(
                        round(
                            (last_tok_t - turn_start_t) if last_tok_t is not None else (time.perf_counter() - turn_start_t),
                            2,
                        )
                        if not tool_calls
                        else None
                    ),
                    prompt_tokens=prompt_toks,
                    completion_tokens=comp_toks,
                    decode_tok_s=round(decode_tok_s, 1) if decode_tok_s is not None else None,
                    conf_score=round(conf.score, 3) if conf is not None else None,
                )

                assistant_msg: dict[str, Any] = {
                    "role": "assistant",
                    "content": content_buf or None,
                }
                if reasoning_buf:
                    assistant_msg["reasoning_content"] = reasoning_buf
                if tool_calls:
                    assistant_msg["tool_calls"] = tool_calls
                self.messages.append(assistant_msg)
                if content_buf.strip():
                    self.memory.log_message("assistant", content_buf)

                if not tool_calls:
                    band.prompt_tokens = int(usage.get("prompt_tokens") or band.prompt_tokens)
                    band.completion_tokens += int(usage.get("completion_tokens") or 0)
                    # Phase 3: PhaseGuard + GATES.json completion check on project/scratch edits.
                    if phase_guard.active and phase_guard.code_edits() and not gates_verified_retried and not force_no_tools:
                        g_rep = None
                        approved_gates = []
                        skipped_gates: list[str] = []
                        if locked_gates:
                            for _g in locked_gates:
                                _ok, _why = await self._request_approval("run_command", {"command": _g.cmd})
                                if _ok:
                                    approved_gates.append(_g)
                                else:
                                    skipped_gates.append(_g.id)
                                    self._print_note(f"◇ Gate `{_g.id}` skipped ({_why})", style="warn")
                            if approved_gates:
                                g_rep = await asyncio.to_thread(
                                    verify_gates,
                                    self.cwd,
                                    approved_gates,
                                    sandbox_mode=self.sandbox_mode,
                                )
                            if skipped_gates:
                                self._print_note(
                                    f"◇ PhaseGuard: gate(s) skipped by policy: {', '.join(skipped_gates)}",
                                    style="warn",
                                )
                        eval_gates = approved_gates if skipped_gates else locked_gates
                        can_done, why_not = phase_guard.can_finish(gates=eval_gates, gate_report=g_rep)
                        if not can_done:
                            gates_verified_retried = True
                            self._print_note(f"◇ PhaseGuard ({phase_guard.phase}): {why_not} -> verifying before finishing", style=ACCENT_HEX)
                            self.messages.append(
                                {
                                    "role": "user",
                                    "content": (
                                        f"[PHASE GUARD: {why_not}. "
                                        "Run `run_checks` (or fix the failing gate) now before declaring this task complete.]"
                                    ),
                                }
                            )
                            continue

                    # Phase 3: Auto Parked-KV Goldfish blind review on substantial project/scratch diffs.
                    if (
                        phase_guard.active
                        and not goldfish_ran
                        and os.environ.get("BAYMAX_GOLDFISH", "1") != "0"
                        and (self.last_prompt_tokens >= 1024 or os.environ.get("BAYMAX_GOLDFISH_FORCE") == "1")
                        and (len(phase_guard.code_edits()) >= 2 or band.net_loc_delta >= 60 or self.deep_mode == "on")
                    ):
                        goldfish_ran = True
                        diff_dig = await asyncio.to_thread(collect_diff_digest, self.cwd, phase_guard.code_edits())
                        if diff_dig:
                            try:
                                async with self._live_status_ticker(f"{BRAND_NAME} Goldfish blind review (Elephant KV parked)"):
                                    g_verdict = await run_goldfish_review(
                                        spec_or_goal=last_user_plain,
                                        diff_digest=diff_dig,
                                        gates=locked_gates,
                                        client=self.client,
                                        model=self._active_model(),
                                        inference_lock=self.governor.inference_lock,
                                    )
                                g_ok = bool(g_verdict.get("passed"))
                                self._print_note(
                                    f"◇ Goldfish: {'passed' if g_ok else 'flagged ' + str(len(g_verdict.get('blind_risks') or [])) + ' risk(s)'}",
                                    style="muted" if g_ok else ACCENT_HEX,
                                )
                                for risk in (g_verdict.get("blind_risks") or [])[:3]:
                                    self._print_note(f"  risk: {risk}", style=ACCENT_HEX)
                            except Exception:
                                pass

                    # Phase 2: deterministic Claim-to-Evidence Ledger (checks raw CCR blobs too).
                    ledger = audit_claims(
                        last_user_plain,
                        content_buf,
                        turn_tool_outputs,
                        raw_blobs=self._turn_raw_outputs,
                    )
                    if badge := ledger.format_badge():
                        self._print_note(f"◇ {badge}", style=ACCENT_HEX if ledger.has_risk else "muted")
                    if (
                        ledger.has_risk
                        and not da_retried
                        and os.environ.get("BAYMAX_DEVILS_ADVOCATE", "1") != "0"
                        and not _PURE_GREETING_RE.match(last_user_plain.strip())
                        and not force_no_tools
                        and (ledger.unbacked or (ledger.saw_dispatch_only and ledger.dispatched))
                    ):
                        da_retried = True
                        da_prompt = build_devils_advocate_prompt(ledger)
                        da_msgs = build_request_messages(
                            prefix_cwd,
                            [*self.messages, {"role": "user", "content": da_prompt}],
                            tools_enabled=self.policy.tools_enabled,
                            memory_note=prefix_mem_note,
                            current_date=prefix_date,
                        )
                        da_parts: list[str] = []
                        try:
                            async with self._live_status_ticker(f"{BRAND_NAME} checking claims vs tool outputs"):
                                async with self.governor.inference_lock:
                                    async with contextlib.aclosing(
                                        self.client.stream_chat(
                                            model=self._active_model(),
                                            messages=da_msgs,
                                            thinking_level="off",
                                            tools=step_tools,
                                            temperature=0.0,
                                            max_tokens=160,
                                        )
                                    ) as da_stream:
                                        async for da_ev in da_stream:
                                            if da_ev.kind == "content" and da_ev.text:
                                                da_parts.append(da_ev.text)
                        except Exception:
                            da_parts = []
                        da_txt = "".join(da_parts).strip()
                        if da_txt and "<tool_call>" not in da_txt:
                            self._print_note(f"◇ evidence audit: {da_txt}", style=ACCENT_HEX)
                            self.messages.append({"role": "user", "content": da_prompt})
                            self.messages.append({"role": "assistant", "content": da_txt})

                    # Upgrade #3: Execution-verified TDD verify-and-repair loop when checks fail after edits.
                    if (
                        edited_files
                        and failed_check_info is not None
                        and code_repair_attempts < max_code_repairs
                        and self.policy.tools_enabled
                        and not force_no_tools
                    ):
                        code_repair_attempts += 1
                        fail_cmd, fail_tail = failed_check_info
                        diff_digest = await asyncio.to_thread(collect_diff_digest, self.cwd, edited_files)
                        self._print_note(
                            f"◇ verify-and-repair ({code_repair_attempts}/{max_code_repairs}): `{fail_cmd}` failed -> patching root cause...",
                            style=ACCENT_HEX,
                        )
                        self.messages.append(
                            {
                                "role": "user",
                                "content": build_repair_nudge(
                                    code_repair_attempts,
                                    max_code_repairs,
                                    fail_cmd,
                                    fail_tail,
                                    diff_digest,
                                ),
                            }
                        )
                        continue

                    # Upgrade #2: Optional `/deep` adversarial critic & refinement pass.
                    wants_deep_critic = bool(
                        content_buf.strip()
                        and not _PURE_GREETING_RE.match(last_user_plain.strip())
                        and (
                            self.deep_mode == "on"
                            or one_shot_deep
                            or (
                                self.deep_mode == "auto"
                                and (eff_thinking in ("high", "xhigh") or plan_active or bool(edited_files) or one_shot_tdd)
                            )
                        )
                    )
                    if wants_deep_critic:
                        ev_parts = [f"[{nm} ok={ok}]\n{out[:550]}" for nm, ok, out in turn_tool_outputs[-4:]]
                        if edited_files:
                            dd = await asyncio.to_thread(collect_diff_digest, self.cwd, edited_files)
                            if dd:
                                ev_parts.append(f"[git diff]\n{dd}")
                        ev_digest = "\n\n".join(ev_parts)
                        async with self._live_status_ticker(f"{BRAND_NAME} deep critic verifying answer"):
                            critique = await run_adversarial_critic(
                                user_prompt=last_user_plain,
                                draft=content_buf,
                                evidence_digest=ev_digest,
                                client=self.client,
                                model=self._active_model(),
                                inference_lock=self.governor.inference_lock,
                            )
                        if critique.get("passed"):
                            self._print_note("◇ deep critic: verified (no flaws found)", style="muted")
                        elif critique.get("flaws"):
                            flaws = list(critique["flaws"])
                            self._print_note(
                                f"◇ deep critic caught {len(flaws)} issue(s) -> refining final answer...",
                                style=ACCENT_HEX,
                            )
                            async with self._live_status_ticker(f"{BRAND_NAME} refining verified answer"):
                                refined = await refine_from_critique(
                                    user_prompt=last_user_plain,
                                    draft=content_buf,
                                    flaws=flaws,
                                    evidence_digest=ev_digest,
                                    client=self.client,
                                    model=self._active_model(),
                                    inference_lock=self.governor.inference_lock,
                                    max_tokens=load_budget.default_max_tokens,
                                )
                            if refined:
                                content_buf = refined
                                self.last_answer = refined
                                assistant_msg["content"] = refined
                                self.console.print(Text(f"◆ {BRAND_NAME} (verified)", style="brand"))
                                r_out = self.console.file
                                r_tty = bool(getattr(r_out, "isatty", lambda: False)())
                                r_w = max(56, min(100, int(getattr(self.console, "width", 84) or 84)))
                                r_md = TerminalMarkdownStream(r_out.write, is_tty=r_tty, width=r_w)
                                r_md.feed(refined)
                                r_md.finish()
                                r_out.flush()

                    ans_dict = (gate or {}).get("answers") or {}
                    lane_d = ans_dict.get("route_lane") or {}
                    used_tools = sorted({name for name, _ok, _out in turn_tool_outputs})
                    pred_lane = str(lane_d.get("choice") or "heuristic") if (gate or {}).get("head_loaded") else "heuristic"
                    self.last_prompt_text = last_user_plain
                    self.last_gate_lane = pred_lane
                    inferred = infer_turn_labels(
                        last_user_plain,
                        tools=used_tools,
                        web_used=web_budget_state["used"],
                        plan_active=plan_active,
                        eff_think=eff_thinking,
                        edited_files_count=len(edited_files),
                    )
                    self.memory.log_gate_turn(
                        {
                            "prompt": last_user_plain[:600],
                            "cwd": str(self.cwd),
                            "gate_lane": pred_lane,
                            "gate_conf": lane_d.get("confidence"),
                            "inferred_labels": inferred,
                            "mismatch": bool((gate or {}).get("head_loaded") and pred_lane != inferred["route_lane"]),
                            "think_mode": self.thinking_level,
                            "eff_think": eff_thinking,
                            "web_used": web_budget_state["used"],
                            "tools": used_tools,
                            "wall_s": round(time.perf_counter() - turn_start_t, 2),
                            "decode_tok_s": round(decode_tok_s, 1) if decode_tok_s is not None else None,
                            "conf_score": conf.score if conf is not None else None,
                            "band": band.summary(),
                            "tool_sizes": self._turn_tool_sizes[:16],
                        }
                    )
                    if edited_files and passed_check_cmd and content_buf.strip():
                        self.memory.kb.upsert_episode(
                            title=(last_user_plain.strip().splitlines()[0] if last_user_plain.strip() else "Code fix")[:100],
                            problem=last_user_plain,
                            fix=content_buf.strip(),
                            files=edited_files,
                            tags=["verified", passed_check_cmd],
                        )
                    break

                if planning_only_turn and tool_calls:
                    blocked_mut = [
                        tc for tc in tool_calls
                        if str((tc.get("function") or {}).get("name") or "") in (
                            "write_file", "edit_file", "edit_symbol", "multi_edit", "run_command", "http_download"
                        )
                    ]
                    if blocked_mut:
                        self._print_note(
                            f"◇ blocked {len(blocked_mut)} write/command call(s) on planning turn (awaiting your plan approval)",
                            style=ACCENT_HEX,
                        )
                        for btc in blocked_mut:
                            b_name = str((btc.get("function") or {}).get("name") or "tool")
                            self.messages.append(
                                {
                                    "role": "tool",
                                    "tool_call_id": btc.get("id") or f"plan_block_{b_name}",
                                    "name": b_name,
                                    "content": (
                                        "Blocked (planning turn — not in `/auto` mode): the user asked for a plan/recommendation, "
                                        "not to modify files yet. Present your grounded recommendation & implementation plan now, "
                                        "and ask for confirmation before writing or running build commands."
                                    ),
                                }
                            )
                        tool_calls = [tc for tc in tool_calls if tc not in blocked_mut]
                        if not tool_calls:
                            continue

                before_msg_n = len(self.messages)
                batch_cmd_by_id: dict[str, str] = {}
                for tc in tool_calls:
                    fn = tc.get("function") or {}
                    t_nm = str(fn.get("name") or "")
                    band.tool_calls += 1
                    if t_nm in ("write_file", "edit_file", "edit_symbol", "multi_edit"):
                        p_args, p_err = repair_tool_json_args(fn.get("arguments") or "{}")
                        if p_err is None and isinstance(p_args, dict) and p_args.get("path"):
                            p_str = str(p_args["path"])
                            if p_str not in edited_files:
                                edited_files.append(p_str)
                            phase_guard.record_edit(p_str)
                    elif t_nm in ("read_file", "read_symbol", "search_files", "find_references"):
                        p_args, p_err = repair_tool_json_args(fn.get("arguments") or "{}")
                        p_str = str(p_args.get("path") or "") if (p_err is None and isinstance(p_args, dict)) else ""
                        phase_guard.record_read(p_str)
                    elif t_nm == "run_command":
                        p_args, p_err = repair_tool_json_args(fn.get("arguments") or "{}")
                        if p_err is None and isinstance(p_args, dict):
                            batch_cmd_by_id[str(tc.get("id") or "")] = str(p_args.get("command") or "")

                executed_web, skipped_dup, skipped_cap = await self._run_tool_batch(
                    tool_calls,
                    web_budget_state=web_budget_state,
                    streamed_file_tools=live_tool.streamed_file_tools,
                )
                batch_tool_msgs = [m for m in self.messages[before_msg_n:] if m.get("role") == "tool"]
                _verify_cmd_re = re.compile(
                    r"(?:^|[;&|\s])(?:pytest|py\.test|unittest|py_compile|make|cmake|gcc|clang|g\+\+|"
                    r"cargo\s+(?:test|check|build)|go\s+(?:test|vet|build)|npm\s+(?:test|run\s+(?:test|build|lint|typecheck))|"
                    r"pnpm\s+(?:test|build)|tsc|ruff|mypy|flake8|eslint|node\s+--check)\b",
                    re.IGNORECASE,
                )
                for m in batch_tool_msgs:
                    t_mname = str(m.get("name") or "")
                    tc_id_m = str(m.get("tool_call_id") or "")
                    out_s = self._turn_tool_raw_by_id.get(tc_id_m, str(m.get("content") or ""))
                    ok_m = not out_s.startswith("Error:")
                    turn_tool_outputs.append((t_mname, ok_m, out_s))
                    if t_mname == "load_tools" and ok_m:
                        try:
                            lt_data = json.loads(out_s)
                            for grp in lt_data.get("groups") or []:
                                if grp == "all":
                                    self.unlocked_tool_groups.update(TOOL_GROUPS.keys())
                                elif grp in TOOL_GROUPS:
                                    self.unlocked_tool_groups.add(grp)
                        except ValueError:
                            pass
                    if t_mname in ("write_file", "edit_file", "edit_symbol") and ok_m:
                        if m_loc := re.search(r"\[ponytail:[^\]]*net ([+-]?\d+)\)", out_s):
                            band.net_loc_delta += int(m_loc.group(1))
                    if t_mname == "run_checks":
                        if ok_m and '"ok":true' in out_s.replace(" ", ""):
                            passed_check_cmd = "run_checks"
                            failed_check_info = None
                            phase_guard.record_check(True)
                        elif not ok_m or '"ok":false' in out_s.replace(" ", ""):
                            failed_check_info = ("run_checks", out_s[-1200:])
                            phase_guard.record_check(False)
                    elif t_mname == "run_command":
                        cmd_txt_m = batch_cmd_by_id.get(tc_id_m, "")
                        is_verify_cmd = bool(_verify_cmd_re.search(cmd_txt_m))
                        if ok_m and re.search(r"^exit_code:\s*0\b", out_s, re.MULTILINE) and is_verify_cmd:
                            passed_check_cmd = "run_command"
                            failed_check_info = None
                            phase_guard.record_check(True)
                        elif (not ok_m or ("exit_code:" in out_s and not re.search(r"^exit_code:\s*0\b", out_s, re.MULTILINE))) and (
                            is_verify_cmd or any(k in out_s.lower() for k in ("pytest", "unittest", "traceback", "failed", "error:"))
                        ):
                            failed_check_info = ("run_command", out_s[-1200:])
                            phase_guard.record_check(False)

                # Keep `self.messages` strictly append-only during a turn: mutating earlier
                # `role: "tool"` messages invalidates Qwen3.6 DeltaNet/KV prefix reuse and
                # forces 100–200s full CPU re-prefills from token 0.

                if step_tracker is not None and step_tracker.steps:
                    batch_tools = [
                        str(m.get("name") or "")
                        for m in self.messages[before_msg_n:]
                        if m.get("role") == "tool"
                    ]
                    latest_note = ""
                    for m in reversed(self.messages[before_msg_n:]):
                        if m.get("role") == "tool":
                            latest_note = " ".join(str(m.get("content") or "").splitlines()[:2])[:90]
                            break
                    step_tracker.advance(batch_tools, latest_note)
                    if sp_txt := step_tracker.summary_prompt():
                        self.messages.append({"role": "user", "content": sp_txt})

                batch_sig = json.dumps(
                    [
                        ((tc.get("function") or {}).get("name"), (tc.get("function") or {}).get("arguments"))
                        for tc in tool_calls
                    ],
                    sort_keys=True,
                )
                exact_repeat = batch_sig in seen_batch_sigs
                seen_batch_sigs.add(batch_sig)
                if exact_repeat or (skipped_dup > 0 and executed_web == 0):
                    dup_web_streak += 1
                elif executed_web > 0:
                    dup_web_streak = 0

                # Track non-web loop health (failures, repeated subsystem hammering, external deliveries).
                batch_all_failed = bool(batch_tool_msgs) and all(
                    _tool_output_failed(str(m.get("content") or "")) for m in batch_tool_msgs
                )
                if batch_all_failed:
                    cmd_error_streak += 1
                else:
                    cmd_error_streak = 0

                cmd_pairs = [
                    (batch_cmd_by_id[str(tm.get("tool_call_id") or "")], tm)
                    for tm in batch_tool_msgs
                    if str(tm.get("tool_call_id") or "") in batch_cmd_by_id
                ]
                if cmd_pairs:
                    targets = {_extract_cmd_target(c) for c, _ in cmd_pairs if _extract_cmd_target(c)}
                    if len(targets) == 1:
                        tgt = next(iter(targets))
                        if tgt == last_cmd_target:
                            same_target_streak += 1
                        else:
                            last_cmd_target = tgt
                            same_target_streak = 1
                    else:
                        last_cmd_target = ""
                        same_target_streak = 0
                    for cmd_s, tm in cmd_pairs:
                        tm_raw = self._turn_tool_raw_by_id.get(str(tm.get("tool_call_id") or ""), str(tm.get("content") or ""))
                        if _is_delivery_cmd(cmd_s) and not _tool_output_failed(tm_raw):
                            delivery_ok_count += 1
                            last_delivery_cmd = cmd_s.strip()[:140]
                else:
                    last_cmd_target = ""
                    same_target_streak = 0

                delivery_pause = bool(
                    delivery_ok_count >= 2
                    or (delivery_ok_count >= 1 and bool(_RETRY_DELIVERY_USER_RE.search(last_user_plain)))
                )
                early_web_done = web_budget_state["used"] >= 3 and has_sufficient_web_evidence(turn_tool_outputs)
                err_stop_at = 5 if autonomous_turn else 3
                same_stop_at = 6 if autonomous_turn else 4
                if delivery_pause:
                    force_no_tools = True
                    self._print_note(
                        f"◇ delivery checkpoint ({last_delivery_cmd[:60]}) -> stopping retries and asking for confirmation",
                        style=ACCENT_HEX,
                    )
                    self.messages.append(
                        {
                            "role": "user",
                            "content": (
                                f"[ACTION CHECKPOINT: A send/delivery command just returned exit_code: 0 (`{last_delivery_cmd}`). "
                                "Do NOT run any more send/retry commands or claim guaranteed receipt. "
                                "Summarize concisely what ran, its exact output, and ask the user to confirm whether it arrived.]"
                            ),
                        }
                    )
                elif cmd_error_streak == 2 and autonomous_turn and not exact_repeat:
                    self.messages.append(
                        {
                            "role": "user",
                            "content": (
                                "[SELF-HEAL: The last 2 tool commands failed. Switch strategy instead of repeating the same command — "
                                "e.g., if a global install (`dnf`/`apt`) failed or lacked root, download/install locally into "
                                "`~/.local/opt/` + `~/.local/bin/`, `.venv/`, or a project-local wrapper, and continue.]"
                            ),
                        }
                    )
                elif cmd_error_streak >= err_stop_at or same_target_streak >= same_stop_at or _step >= step_pause_at:
                    force_no_tools = True
                    why_stop = (
                        f"{cmd_error_streak} consecutive tool failures"
                        if cmd_error_streak >= err_stop_at
                        else (
                            f"{same_target_streak} consecutive `{last_cmd_target}` command steps"
                            if same_target_streak >= same_stop_at
                            else f"step budget ({_step + 1}/{max_steps})"
                        )
                    )
                    self._print_note(f"◇ loop guard ({why_stop}) -> pausing to summarize progress", style=ACCENT_HEX)
                    self.messages.append(
                        {
                            "role": "user",
                            "content": (
                                f"[TOOLS PAUSED ({why_stop}). Do NOT emit `<tool_call>` or keep retrying the same failing command. "
                                "Give a concise honest summary of what was actually created/verified (exact paths & exit codes) "
                                "and ONLY list hard blockers that genuinely require the user (root password, physical device, credentials) "
                                "or the exact single command to resume. Do NOT dump filler 'Questions for You'.]"
                            ),
                        }
                    )
                elif exact_repeat or dup_web_streak >= 2 or skipped_cap > 0 or web_budget_state["used"] >= web_budget_state["max_calls"] or early_web_done:
                    force_no_tools = True
                    label = "◇ repeated tool call -> synthesizing final response directly..." if exact_repeat and executed_web == 0 and skipped_dup == 0 else "◇ web lookups complete -> synthesizing final response directly..."
                    self._print_note(label, style=ACCENT_HEX)
                    self.messages.append(
                        {
                            "role": "user",
                            "content": (
                                "[TOOLS ARE NOW DISABLED FOR THIS FINAL TURN. Do NOT output `<tool_call>` or call any tool. "
                                "Write your complete, honest final Markdown answer now from the evidence already gathered above, "
                                "clearly explaining any infeasibility or missing online data.]"
                            ),
                        }
                    )
                elif skipped_dup > 0 and executed_web == 0:
                    unread = self._extract_unread_urls(turn_tool_outputs, web_budget_state)
                    if unread:
                        self.messages.append(
                            {
                                "role": "user",
                                "content": (
                                    "[Duplicate `web_search` calls were skipped; do NOT run `web_search` again. Call `fetch_url` on one "
                                    "of these unread URLs or write the full final answer directly: "
                                    + ", ".join(unread)
                                    + "]"
                                ),
                            }
                        )
                    else:
                        force_no_tools = True
                        self.messages.append(
                            {
                                "role": "user",
                                "content": (
                                    "[TOOLS ARE NOW DISABLED — no unread web targets remain. Do NOT emit `<tool_call>`; write your complete final answer now.]"
                                ),
                            }
                        )
        finally:
            self.policy.autonomous_local = prev_autonomous_local


_DELIVERY_CMD_RE = re.compile(
    r"(?:kdeconnect-cli\b.*(?:--share|--send|--ping-msg)|"
    r"(?:dbus-send|gdbus)\b.*(?:shareFile|sendFile|SendFile)|"
    r"\bsendmail\b|\bnotify-send\b|\bscp\s+|\bcurl\b.*(?:-F\s|--upload-file))",
    re.IGNORECASE,
)
_RETRY_DELIVERY_USER_RE = re.compile(
    r"\b(?:no\s+file|not\s+received|didn'?t\s+(?:receive|get)|still\s+(?:nothing|no)|resend|send\s+again)\b",
    re.IGNORECASE,
)


def _extract_cmd_target(cmd: str) -> str:
    low = (cmd or "").strip().lower()
    if not low:
        return ""
    if "kdeconnect" in low:
        return "kdeconnect"
    toks = low.split()
    i = 0
    skip_wrapper = False
    while i < len(toks):
        tok = toks[i]
        if tok in ("sudo", "env", "timeout", "nohup"):
            skip_wrapper = True
            i += 1
            if tok == "sudo":
                while i < len(toks) and toks[i].startswith("-"):
                    flag = toks[i]
                    i += 1
                    if flag in ("-u", "-g", "-c", "-d", "-h", "-p", "-r", "-t") and i < len(toks):
                        i += 1
            elif tok == "timeout":
                while i < len(toks) and toks[i].startswith("-"):
                    flag = toks[i]
                    i += 1
                    if flag in ("-s", "-k") and i < len(toks):
                        i += 1
                if i < len(toks) and toks[i][0].isdigit():
                    i += 1
            continue
        if skip_wrapper and (tok.startswith("-") or ("=" in tok and not tok.startswith("/"))):
            i += 1
            continue
        if "=" in tok and not tok.startswith(("-", "/")):
            i += 1
            continue
        return Path(tok).name[:32]
    return ""


def _is_delivery_cmd(cmd: str) -> bool:
    return bool(_DELIVERY_CMD_RE.search(cmd or ""))


def _fmt_duration(secs: float) -> str:
    s = max(0.0, float(secs))
    if s < 60.0:
        return f"{s:.1f}s"
    mins = int(s // 60)
    rem = s - mins * 60
    return f"{mins}m {rem:04.1f}s"


def _tool_output_failed(out_s: str) -> bool:
    s = (out_s or "").lstrip()
    if s.startswith("Error:"):
        return True
    if s.startswith("exit_code:") and not s.startswith("exit_code: 0"):
        return True
    return False


# Backwards-compatible aliases for callers importing older names.
DiviTerminalApp = BaymaxTerminalApp
AgentTUI = BaymaxTerminalApp
