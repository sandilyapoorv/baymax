"""Full-screen pure-black (#000000) Textual TUI for Baymax ♥ with #FFC799 theme."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any

from rich.text import Text
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widgets import Button, Collapsible, Input, ListItem, ListView, Markdown, Select, Static

from .app import BRAND_NAME
from .client import THINKING_LEVELS, BaymaxClient
from .engine import (
    BAYMAX_MODEL_DISPLAY,
    DEFAULT_HOST,
    DEFAULT_PORT,
    DEFAULT_PROFILE,
    EnginePaths,
    ProfileName,
    engine_status_snapshot,
)
from .memory import BAYMAX_SYSTEM_PROMPT, BaymaxMemoryStore
from .permissions import PermissionMode, ToolAccessPolicy
from .tools import TOOL_SCHEMAS, execute_tool, preview_tool_call

ACCENT_HEX = "#FFC799"

PERMISSION_BRIEFS: dict[PermissionMode, str] = {
    PermissionMode.ASK: "ask: asks before every file write, edit, web lookup, or shell command",
    PermissionMode.AUTO_READ: "auto-read: reads/searches files freely; asks before edits or commands",
    PermissionMode.AUTO_EDIT: "auto-edit: reads and edits files in workspace freely; asks before commands",
    PermissionMode.YOLO: "yolo: auto-executes all tools and shell commands without prompting",
}

THINKING_OPTIONS: list[tuple[str, str]] = [
    ("Thinking: Off", "off"),
    ("Thinking: Low", "low"),
    ("Thinking: Medium", "medium"),
    ("Thinking: High", "high"),
    ("Thinking: Max (xhigh)", "xhigh"),
]

PERMISSION_OPTIONS: list[tuple[str, str]] = [
    ("Perm: ask", PermissionMode.ASK.value),
    ("Perm: auto-read", PermissionMode.AUTO_READ.value),
    ("Perm: auto-edit", PermissionMode.AUTO_EDIT.value),
    ("Perm: yolo", PermissionMode.YOLO.value),
]


class ConversationItem(ListItem):
    """Clickable sidebar item representing one saved conversation."""

    def __init__(self, session_id: str, title: str, updated_at: str) -> None:
        self.session_id = session_id
        self.conv_title = title
        self.updated_at = updated_at
        label = f"[bold {ACCENT_HEX}]{updated_at}[/]\n{title}"
        super().__init__(Static(label))


class BaymaxFullTUI(App[None]):
    """Pure-black (#000000) interactive terminal workbench for Baymax ♥."""

    TITLE = f"{BRAND_NAME}"
    CSS = """
    Screen {
        background: #000000;
        color: #F2ECE6;
    }
    #main-layout {
        background: #000000;
        height: 1fr;
    }
    #sidebar {
        width: 32;
        background: #000000;
        border-right: solid #2B241E;
        padding: 1 1;
    }
    #sidebar-brand {
        color: #FFC799;
        text-style: bold;
        padding: 0 0 1 0;
        background: #000000;
    }
    #new-chat-btn {
        width: 100%;
        background: #000000;
        color: #FFC799;
        border: solid #FFC799;
        margin-bottom: 1;
    }
    #new-chat-btn:hover {
        background: #1C1611;
    }
    #conv-header {
        color: #8A827A;
        padding: 0 0 1 0;
        background: #000000;
    }
    #conv-list {
        height: 1fr;
        background: #000000;
        border: solid #1F1A16;
    }
    #conv-list > ListItem {
        background: #000000;
        padding: 0 1;
        border-bottom: solid #161310;
    }
    #conv-list > ListItem.--highlight {
        background: #1A140F;
        color: #FFC799;
    }
    #workspace-pane {
        width: 1fr;
        background: #000000;
    }
    #controls-bar {
        height: auto;
        background: #000000;
        border-bottom: solid #2B241E;
        padding: 0 1;
    }
    #controls-row {
        height: auto;
        background: #000000;
        padding-top: 1;
    }
    Select {
        width: 24;
        margin-right: 1;
        background: #000000;
        color: #FFC799;
        border: solid #3D332B;
    }
    Select > SelectCurrent {
        background: #000000;
        color: #FFC799;
    }
    SelectOverlay {
        background: #000000;
        border: solid #FFC799;
    }
    #toggle-thoughts, #toggle-tools, #quit-btn {
        min-width: 16;
        margin-right: 1;
        background: #000000;
        color: #FFC799;
        border: solid #3D332B;
    }
    #toggle-thoughts:hover, #toggle-tools:hover, #quit-btn:hover {
        border: solid #FFC799;
        background: #14100C;
    }
    #perm-brief {
        background: #000000;
        color: #9A9086;
        padding: 0 0 1 0;
    }
    #chat-scroll {
        height: 1fr;
        background: #000000;
        padding: 1 2;
    }
    .msg-user {
        background: #0B0908;
        border-left: thick #FFC799;
        padding: 0 1;
        margin: 0 0 1 0;
    }
    .msg-assistant {
        background: #000000;
        padding: 0 1;
        margin: 0 0 1 0;
    }
    .msg-meta {
        color: #8A827A;
        background: #000000;
        padding: 0 1 1 1;
    }
    .tool-card {
        background: #050505;
        border: solid #332920;
        padding: 0 1;
        margin: 0 0 1 0;
    }
    Collapsible {
        background: #000000;
        border: solid #26201B;
        margin: 0 0 1 0;
        padding: 0 1;
    }
    CollapsibleTitle {
        background: #000000;
        color: #FFC799;
    }
    .thought-body {
        background: #000000;
        color: #A0968C;
    }
    #approval-dock {
        display: none;
        height: auto;
        background: #080705;
        border: solid #FFC799;
        margin: 0 2 1 2;
        padding: 1 1;
    }
    #approval-dock.visible {
        display: block;
    }
    #approval-buttons {
        height: auto;
        padding-top: 1;
        background: #080705;
    }
    #approve-once, #approve-session, #approve-deny {
        margin-right: 1;
        background: #000000;
        border: solid #FFC799;
        color: #FFC799;
    }
    #approve-deny {
        border: solid #E06C75;
        color: #E06C75;
    }
    #input-dock {
        height: auto;
        background: #000000;
        border-top: solid #2B241E;
        padding: 1 2;
    }
    #prompt-input {
        width: 100%;
        background: #000000;
        color: #F2ECE6;
        border: solid #FFC799;
    }
    """

    BINDINGS = [
        Binding("ctrl+q", "quit_baymax", "Quit & Free RAM"),
        Binding("ctrl+t", "cycle_thinking", "Thinking Effort"),
        Binding("ctrl+o", "toggle_thoughts", "Show/Hide Thoughts"),
        Binding("shift+tab", "cycle_permissions", "Cycle Permissions"),
    ]

    def __init__(
        self,
        *,
        base_url: str = f"http://{DEFAULT_HOST}:{DEFAULT_PORT}",
        api_key: str | None = None,
        model: str | None = None,
        cwd: Path | None = None,
        thinking: str = "medium",
        mode: PermissionMode = PermissionMode.AUTO_READ,
        profile: ProfileName = DEFAULT_PROFILE,
        engine_paths: EnginePaths | None = None,
        memory_store: BaymaxMemoryStore | None = None,
        initial_prompt: str | None = None,
    ) -> None:
        super().__init__()
        self.base_url = base_url.rstrip("/")
        self.client = BaymaxClient(base_url=self.base_url, api_key=api_key or "local")
        self.configured_model = model
        self.cwd = (cwd or Path.cwd()).resolve()
        self.thinking_level = thinking if thinking in THINKING_LEVELS else "medium"
        self.profile_name = profile
        self.engine_paths = engine_paths or EnginePaths.discover()
        self.memory = memory_store or BaymaxMemoryStore()
        self.policy = ToolAccessPolicy(cwd=self.cwd, mode=mode)
        self._initial_prompt = initial_prompt
        self.messages: list[dict[str, Any]] = []
        self.show_thinking = False
        self.busy = False
        self._approval_future: asyncio.Future[tuple[str, str]] | None = None
        self.last_answer = ""
        self.last_decode_tok_s: float | None = None

    def compose(self) -> ComposeResult:
        with Horizontal(id="main-layout"):
            with Vertical(id="sidebar"):
                yield Static(f"◆ {BRAND_NAME}", id="sidebar-brand")
                yield Button("+ New Chat", id="new-chat-btn")
                yield Static("Previous Conversations", id="conv-header")
                yield ListView(id="conv-list")
            with Vertical(id="workspace-pane"):
                with Vertical(id="controls-bar"):
                    with Horizontal(id="controls-row"):
                        yield Select(THINKING_OPTIONS, value=self.thinking_level, allow_blank=False, id="think-effort")
                        yield Button("Thoughts: Fold", id="toggle-thoughts")
                        yield Select(PERMISSION_OPTIONS, value=self.policy.mode.value, allow_blank=False, id="perm-select")
                        yield Button("Tools: ON", id="toggle-tools")
                        yield Button("Exit", id="quit-btn")
                    yield Static(self._render_permission_brief(), id="perm-brief")
                yield VerticalScroll(id="chat-scroll")
                with Vertical(id="approval-dock"):
                    yield Static("", id="approval-text")
                    with Horizontal(id="approval-buttons"):
                        yield Button("Allow Once", id="approve-once")
                        yield Button("Allow Session", id="approve-session")
                        yield Button("Deny", id="approve-deny")
                with Horizontal(id="input-dock"):
                    yield Input(placeholder="Ask Baymax ♥ anything (auto web, code, files), or /memory, /compact, /help...", id="prompt-input")

    def on_mount(self) -> None:
        self._refresh_sidebar()
        self._append_system_note(
            f"{BRAND_NAME} ready · Pure Black UI (#000000 / {ACCENT_HEX}) · Select a conversation on the left or start typing below."
        )
        self.query_one("#prompt-input", Input).focus()
        if self._initial_prompt:
            prompt = self._initial_prompt
            self._initial_prompt = None
            self.run_worker(self._process_user_text(prompt), exclusive=True)

    def _render_permission_brief(self) -> Text:
        t = Text("Permissions: ")
        for idx, mode in enumerate(PermissionMode.cycle_order()):
            if idx:
                t.append("  │  ", style="#4A423B")
            brief = PERMISSION_BRIEFS[mode]
            style = f"bold {ACCENT_HEX}" if mode == self.policy.mode else "#8A827A"
            t.append(brief, style=style)
        return t

    def _refresh_perm_brief(self) -> None:
        self.query_one("#perm-brief", Static).update(self._render_permission_brief())

    def _refresh_sidebar(self) -> None:
        lv = self.query_one("#conv-list", ListView)
        lv.clear()
        for conv in self.memory.list_conversations(limit=40):
            lv.append(ConversationItem(conv["session_id"], conv["title"], conv["updated_at"]))

    def _append_system_note(self, msg: str) -> None:
        scroll = self.query_one("#chat-scroll", VerticalScroll)
        scroll.mount(Static(Text(msg, style="#9A9086"), classes="msg-meta"))
        scroll.scroll_end(animate=False)

    def _append_user_card(self, text: str) -> None:
        from .onboarding import load_user_profile

        uname = load_user_profile(self.memory.root).user_name or "You"
        scroll = self.query_one("#chat-scroll", VerticalScroll)
        t = Text()
        t.append(f"{uname} ❯ ", style=f"bold {ACCENT_HEX}")
        t.append(text, style="#F2ECE6")
        scroll.mount(Static(t, classes="msg-user"))
        scroll.scroll_end(animate=False)

    def _clear_chat_view(self) -> None:
        scroll = self.query_one("#chat-scroll", VerticalScroll)
        for child in list(scroll.children):
            child.remove()

    def _sync_thought_boxes(self) -> None:
        btn = self.query_one("#toggle-thoughts", Button)
        btn.label = "Thoughts: Show" if self.show_thinking else "Thoughts: Fold"
        for col in self.query("Collapsible.thought-box"):
            col.collapsed = not self.show_thinking

    def action_quit_baymax(self) -> None:
        self.exit()

    def action_toggle_thoughts(self) -> None:
        self.show_thinking = not self.show_thinking
        self._sync_thought_boxes()

    def action_cycle_thinking(self) -> None:
        idx = THINKING_LEVELS.index(self.thinking_level)
        self.thinking_level = THINKING_LEVELS[(idx + 1) % len(THINKING_LEVELS)]
        self.query_one("#think-effort", Select).value = self.thinking_level

    def action_cycle_permissions(self) -> None:
        self.policy.mode = self.policy.mode.next_mode()
        self.query_one("#perm-select", Select).value = self.policy.mode.value
        self._refresh_perm_brief()

    def on_select_changed(self, event: Select.Changed) -> None:
        if event.select.id == "think-effort" and event.value in THINKING_LEVELS:
            self.thinking_level = str(event.value)
        elif event.select.id == "perm-select" and isinstance(event.value, str):
            self.policy.mode = PermissionMode(event.value)
            self._refresh_perm_brief()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        bid = event.button.id
        if bid == "toggle-thoughts":
            self.action_toggle_thoughts()
        elif bid == "toggle-tools":
            self.policy.tools_enabled = not self.policy.tools_enabled
            event.button.label = "Tools: ON" if self.policy.tools_enabled else "Tools: OFF"
        elif bid == "quit-btn":
            self.action_quit_baymax()
        elif bid == "new-chat-btn":
            if not self.busy:
                self.messages.clear()
                self.memory.start_new_session()
                self._clear_chat_view()
                self._append_system_note("Started a fresh conversation.")
                self.query_one("#prompt-input", Input).focus()
        elif bid in ("approve-once", "approve-session", "approve-deny") and self._approval_future is not None:
            decision = "once" if bid == "approve-once" else ("session" if bid == "approve-session" else "deny")
            self.query_one("#approval-dock").remove_class("visible")
            if not self._approval_future.done():
                self._approval_future.set_result((decision, ""))

    def on_list_view_selected(self, event: ListView.Selected) -> None:
        if self.busy:
            self._append_system_note("Wait for the current turn to finish before switching conversations.")
            return
        if isinstance(event.item, ConversationItem):
            loaded = self.memory.load_conversation(event.item.session_id)
            self.messages = list(loaded)
            self._clear_chat_view()
            scroll = self.query_one("#chat-scroll", VerticalScroll)
            for msg in loaded:
                if msg["role"] == "user":
                    self._append_user_card(msg["content"])
                elif msg["role"] == "assistant":
                    scroll.mount(Markdown(msg["content"], classes="msg-assistant"))
            scroll.scroll_end(animate=False)
            self._append_system_note(f"Loaded conversation `{event.item.session_id}` ({len(loaded)} messages).")
            self.query_one("#prompt-input", Input).focus()

    async def on_input_submitted(self, event: Input.Submitted) -> None:
        raw = event.value.strip()
        event.input.value = ""
        if not raw:
            return
        if self.busy:
            self._append_system_note("Baymax ♥ is still generating—please wait a moment.")
            return
        await self._process_user_text(raw)

    async def _request_approval_ui(self, tool_name: str, args: dict[str, Any]) -> tuple[str, str]:
        headline, preview = preview_tool_call(tool_name, args, self.cwd)
        txt = Text()
        txt.append(f"Permission required ({self.policy.mode.value}): ", style=f"bold {ACCENT_HEX}")
        txt.append(headline + "\n", style="bold #F2ECE6")
        if preview:
            txt.append(preview[:600], style="#A0968C")
        self.query_one("#approval-text", Static).update(txt)
        self.query_one("#approval-dock").add_class("visible")
        loop = asyncio.get_running_loop()
        self._approval_future = loop.create_future()
        return await self._approval_future

    async def _process_user_text(self, raw: str) -> None:
        if raw.startswith("/"):
            await self._handle_slash(raw)
            return
        self.busy = True
        try:
            self._append_user_card(raw)
            self.messages.append({"role": "user", "content": raw})
            self.memory.log_message("user", raw)
            self._refresh_sidebar()
            await self._run_agent_turn()
        finally:
            self.busy = False
            self._refresh_sidebar()

    async def _handle_slash(self, raw: str) -> None:
        parts = raw.split(maxsplit=1)
        cmd = parts[0].lower()
        arg = parts[1].strip() if len(parts) > 1 else ""
        if cmd in ("/exit", "/quit"):
            self.action_quit_baymax()
            return
        if cmd == "/clear":
            self.messages.clear()
            self.memory.start_new_session()
            self._clear_chat_view()
            self._append_system_note("Cleared active chat.")
            return
        if cmd == "/compact":
            if len(self.messages) <= 6:
                self._append_system_note("Conversation is already compact.")
                return
            older = self.messages[:-6]
            bullets = [f"- {m.get('role')}: {' '.join(str(m.get('content', '')).split())[:160]}" for m in older if m.get("content")]
            self.messages = [{"role": "user", "content": "[Compacted earlier context]\n" + "\n".join(bullets[-12:])}] + self.messages[-6:]
            self._append_system_note(f"Compacted {len(older)} older turns.")
            return
        if cmd == "/memory":
            res = self.memory.recall(arg)
            self._append_system_note(json.dumps(res, indent=2, ensure_ascii=False))
            return
        if cmd == "/thinking" and arg in THINKING_LEVELS:
            self.thinking_level = arg
            self.query_one("#think-effort", Select).value = arg
            return
        if cmd == "/mode" and arg in {m.value for m in PermissionMode}:
            self.policy.mode = PermissionMode(arg)
            self.query_one("#perm-select", Select).value = arg
            self._refresh_perm_brief()
            return
        if cmd == "/help":
            self._append_system_note(
                "Keys: Ctrl+T thinking | Ctrl+O toggle thoughts | Shift+Tab permissions | Ctrl+Q exit & free RAM\n"
                "Slash: /memory [q] | /compact | /clear | /exit"
            )
            return
        self._append_system_note(f"Unknown command: {cmd} (try /help)")

    def _build_request_messages(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = [{"role": "system", "content": BAYMAX_SYSTEM_PROMPT}]
        note = self.memory.build_context_note()
        if note:
            out.append({"role": "user", "content": f"[Memory context]\n{note}"})
            out.append({"role": "assistant", "content": "Understood."})
        out.extend(self.messages)
        return out

    async def _run_agent_turn(self, max_rounds: int = 8) -> None:
        scroll = self.query_one("#chat-scroll", VerticalScroll)
        snap = await asyncio.to_thread(engine_status_snapshot, self.engine_paths)
        model_id = self.configured_model or (snap.get("health") or {}).get("model") or BAYMAX_MODEL_DISPLAY

        for _ in range(max_rounds):
            t0 = time.perf_counter()
            first_tok_t: float | None = None
            reasoning_buf = ""
            content_buf = ""
            tool_calls: list[dict[str, Any]] = []
            usage: dict[str, Any] = {}
            timings: dict[str, Any] = {}

            thought_body = Static("", classes="thought-body")
            thought_box = Collapsible(
                thought_body,
                title="▸ Thought (click to expand / collapse)",
                collapsed=not self.show_thinking,
                classes="thought-box",
            )
            answer_md = Markdown("", classes="msg-assistant")
            mounted_thought = False
            mounted_answer = False

            try:
                async for ev in self.client.stream_chat(
                    model=model_id,
                    messages=self._build_request_messages(),
                    thinking_level=self.thinking_level,
                    tools=TOOL_SCHEMAS if self.policy.tools_enabled else None,
                ):
                    if ev.kind == "reasoning" and ev.text:
                        if not mounted_thought:
                            scroll.mount(thought_box)
                            mounted_thought = True
                        reasoning_buf += ev.text
                        thought_body.update(reasoning_buf)
                        scroll.scroll_end(animate=False)
                    elif ev.kind == "content" and ev.text:
                        if first_tok_t is None:
                            first_tok_t = time.perf_counter()
                        if not mounted_answer:
                            scroll.mount(answer_md)
                            mounted_answer = True
                        content_buf += ev.text
                        await answer_md.update(content_buf)
                        scroll.scroll_end(animate=False)
                    elif ev.kind == "tool_calls":
                        tool_calls = ev.tool_calls
                    elif ev.kind == "usage":
                        usage = ev.usage or usage
                        timings = ev.timings or timings
            except Exception as exc:
                self._append_system_note(f"Engine error: {exc}")
                return

            elapsed = time.perf_counter() - t0
            ttft = (first_tok_t - t0) if first_tok_t is not None else elapsed
            pred_s = timings.get("predicted_per_second")
            tok_s = float(pred_s) if isinstance(pred_s, (int, float)) else (
                float(usage.get("completion_tokens", 0)) / max(0.05, elapsed - ttft) if usage.get("completion_tokens") else None
            )
            self.last_answer = content_buf
            self.last_decode_tok_s = tok_s
            if mounted_thought:
                thought_box.title = f"Thought ({len(reasoning_buf)} chars — click to expand / collapse)"

            meta = f"{elapsed:.1f}s · TTFT {ttft:.2f}s" + (f" · {tok_s:.1f} tok/s" if tok_s is not None else "")
            scroll.mount(Static(Text(meta, style="#7A726A"), classes="msg-meta"))

            msg_entry: dict[str, Any] = {"role": "assistant", "content": content_buf or None}
            if tool_calls:
                msg_entry["tool_calls"] = tool_calls
            self.messages.append(msg_entry)

            if not tool_calls:
                if content_buf:
                    self.memory.log_message("assistant", content_buf)
                scroll.scroll_end(animate=False)
                break

            for tc in tool_calls:
                fn = tc.get("function") or {}
                t_name = str(fn.get("name") or "")
                try:
                    t_args = json.loads(fn.get("arguments") or "{}")
                except ValueError:
                    t_args = {}

                decision = self.policy.check(t_name, t_args)
                if decision == "deny":
                    out_txt = f"Denied: tools are disabled."
                elif decision == "ask":
                    choice, _ = await self._request_approval_ui(t_name, t_args)
                    if choice == "session":
                        self.policy.allow_always(t_name, t_args)
                        decision = "allow"
                    elif choice == "once":
                        decision = "allow"
                    else:
                        out_txt = f"Denied `{t_name}` by user."
                        decision = "deny"

                if decision == "allow":
                    res = await execute_tool(t_name, t_args, cwd=self.cwd, memory=self.memory)
                    out_txt = res.output
                    card_title = f"[{res.summary}] {t_name}"
                else:
                    card_title = f"[denied] {t_name}"

                preview = out_txt if len(out_txt) <= 700 else out_txt[:700] + "\n..."
                scroll.mount(Static(Text(f"{card_title}\n{preview}", style="#C8B8A6"), classes="tool-card"))
                scroll.scroll_end(animate=False)
                self.messages.append({"role": "tool", "tool_call_id": tc.get("id", "tc"), "name": t_name, "content": out_txt})
