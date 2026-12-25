"""Native Qt6 (PySide6) desktop app for Baymax — quiet workstation craft (<200 MB RAM).

Visual design follows Damir Sokolovsky's `unslop` framework (https://github.com/heydamir/unslop):
  - Quiet matte obsidian chrome (#0A0A0C canvas, #101013 rail, #16161B surfaces, 6-8% hairlines)
  - Single warm copper-peach accent (#E8B88A) reserved for focus, active line, and primary Send
  - Sentence-case hierarchy, 4px spacing grid, weights 400/500, tabular monospace telemetry
  - Rich Markdown/HTML renderer (fenced code blocks with language bars, GFM tables, inline chips)
  - Dedicated Projects section (All-chat, real project/scratch list, quick actions)
  - Floating live `/` slash-command palette covering all 36 Baymax backend commands
  - Zero QtWebEngine, zero Chromium, zero Electron — pure PySide6 QtWidgets (~80-150 MB total)
"""

from __future__ import annotations

import argparse
import html
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

from PySide6.QtCore import QProcess, QProcessEnvironment, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QKeyEvent, QPalette
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QStackedWidget,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

# --- Calibrated neutral ramp + single intentional accent (4px grid) ---
BG = "#0A0A0C"
RAIL = "#101013"
SURFACE = "#151519"
SURFACE_HI = "#1B1B20"
CODE_BG = "#111115"
BORDER = "#242429"
BORDER_SUBTLE = "#1C1C21"
ACCENT = "#E8B88A"
ACCENT_SOFT = "#251E18"
TEXT_1 = "#ECEAE4"
TEXT_2 = "#9A9892"
TEXT_3 = "#676662"
OK_HEX = "#78B58A"
WARN_HEX = "#D9A760"
ERR_HEX = "#D46A6A"

MONO_STACK = "'JetBrains Mono', 'DejaVu Sans Mono', 'Liberation Mono', monospace"

# Complete Baymax slash commands shown in the floating `/` palette.
SLASH_COMMANDS: tuple[tuple[str, str, str, str], ...] = (
    # (command, syntax_hint, category, description)
    ("/help", "/help", "Session", "List every available command"),
    ("/new", "/new", "Session", "Start a fresh conversation"),
    ("/clear", "/clear", "Session", "Clear active conversation and start fresh"),
    ("/chats", "/chats [query]", "Session", "Browse or filter saved conversations"),
    ("/resume", "/resume [#|query]", "Session", "Jump back into a saved conversation"),
    ("/compact", "/compact [focus]", "Session", "Summarize and compress context window"),
    ("/context", "/context", "Session", "Inspect exact token usage vs context limit"),
    ("/btw", "/btw <question>", "Session", "Cache-safe side question (not added to history)"),
    ("/copy", "/copy", "Session", "Copy the last assistant reply to clipboard"),
    ("/good", "/good [note]", "Session", "Log positive feedback for Baymax"),
    ("/bad", "/bad [what should have been done]", "Session", "Log a corrective lesson for Baymax"),
    ("/project", "/project [new [name]|open <path>|all|dir <path>|list]", "Workspace", "Switch scratch, project, or system mode"),
    ("/all", "/all", "Workspace", "Switch to system-wide all-chat ($HOME)"),
    ("/cwd", "/cwd <path>", "Workspace", "Change tool working directory"),
    ("/init", "/init", "Workspace", "Scan folder and generate BAYMAX.md guide"),
    ("/kb", "/kb [index <path> | query]", "Workspace", "Search or index files into kb.db"),
    ("/map", "/map [query]", "Workspace", "Compact AST symbol map of current workspace"),
    ("/memory", "/memory [query]", "Workspace", "Inspect saved facts and learned lessons"),
    ("/checkpoint", "/checkpoint [list|save|restore]", "Workspace", "Create or restore git snapshots"),
    ("/undo", "/undo [steps]", "Workspace", "Undo file edits from write/edit tools"),
    ("/build", "/build [<goal> | resume | status]", "Code", "Multi-file milestone builder with checks"),
    ("/tdd", "/tdd <task>", "Code", "Reproduce, patch, and verify repair loop"),
    ("/deep", "/deep [off|auto|on|best <p>|<p>]", "Code", "Adversarial critic pass or Best-of-2"),
    ("/plan", "/plan <auto|on|off>", "Code", "Draft workflow steps before executing"),
    ("/gates", "/gates [status|run|add <cmd>|clear]", "Code", "Manage acceptance checks (GATES.json)"),
    ("/goldfish", "/goldfish [focus]", "Code", "Zero-context blind diff review (KV parked)"),
    ("/sandbox", "/sandbox [off|workspace|strict]", "Security", "Toggle Bubblewrap shell sandbox"),
    ("/mode", "/mode <ask|auto-read|auto-edit|yolo>", "Security", "Set tool approval policy"),
    ("/tools", "/tools <on|off|clear>", "Security", "Toggle device tools or clear rules"),
    ("/thinking", "/thinking <off|auto|smart-high|low|medium|high|xhigh>", "Engine", "Set reasoning effort"),
    ("/think-view", "/think-view", "Engine", "Expand or collapse streamed reasoning"),
    ("/profile", "/profile [baymax|balanced|lean]", "Engine", "Inspect or switch RAM/speed profile"),
    ("/temp", "/temp <0.0-2.0|default>", "Engine", "Set sampling temperature"),
    ("/start", "/start [profile]", "Engine", "Start local inference engine"),
    ("/stop", "/stop", "Engine", "Stop inference engine and free RAM"),
    ("/status", "/status", "System", "Live server health, RSS, and CPU pinning"),
    ("/load", "/load", "System", "Host RAM pressure, context cap, and load"),
    ("/hardware", "/hardware", "System", "CPU P/E topology and AVX-VNNI status"),
    ("/gate-stats", "/gate-stats", "System", "Option B gate latency and routing stats"),
    ("/jobs", "/jobs [tail <id>|cancel <id>|popup on|off]", "System", "Monitor or cancel background tasks"),
    ("/screen", "/screen [question]", "System", "Capture Wayland screenshot and analyze"),
    ("/voice", "/voice [secs]", "System", "Record voice prompt and transcribe"),
    ("/quit", "/quit", "Session", "Exit app and stop auto-started engine"),
)

STYLESHEET = f"""
* {{
    font-family: "Inter", "Noto Sans", "Liberation Sans", sans-serif;
    color: {TEXT_1};
}}
QMainWindow, QWidget#root {{
    background-color: {BG};
}}
QFrame#rail {{
    background-color: {RAIL};
    border-right: 1px solid {BORDER_SUBTLE};
}}
QFrame#topbar {{
    background-color: {BG};
    border-bottom: 1px solid {BORDER_SUBTLE};
}}
QFrame#composer_wrap {{
    background-color: {BG};
}}
QFrame#composer_box {{
    background-color: {SURFACE};
    border: 1px solid {BORDER};
    border-radius: 12px;
}}
QFrame#composer_box[focused="true"] {{
    border: 1px solid {ACCENT};
}}
QFrame#slash_popup {{
    background-color: {SURFACE};
    border: 1px solid {BORDER};
    border-radius: 10px;
}}
QFrame#approval_card {{
    background-color: {ACCENT_SOFT};
    border: 1px solid #4A3A2B;
    border-radius: 10px;
}}
QFrame#user_bubble {{
    background-color: {SURFACE_HI};
    border: 1px solid {BORDER};
    border-radius: 12px;
}}
QFrame#tool_row_card {{
    background-color: {RAIL};
    border: 1px solid {BORDER_SUBTLE};
    border-radius: 8px;
}}
QFrame#telemetry_card {{
    background-color: transparent;
    border-top: 1px solid {BORDER_SUBTLE};
}}
QPushButton {{
    background-color: transparent;
    border: 1px solid transparent;
    border-radius: 6px;
    padding: 5px 9px;
    font-size: 12px;
    color: {TEXT_2};
}}
QPushButton:hover {{
    background-color: {SURFACE_HI};
    color: {TEXT_1};
}}
QPushButton:disabled {{
    color: {TEXT_3};
}}
QPushButton#ghost_btn {{
    border: 1px solid {BORDER};
    color: {TEXT_1};
    background-color: {SURFACE};
    padding: 6px 12px;
    border-radius: 8px;
    font-weight: 500;
}}
QPushButton#ghost_btn:hover {{
    background-color: {SURFACE_HI};
    border-color: #35353C;
}}
QPushButton#send_btn {{
    background-color: {ACCENT};
    color: #141210;
    border: none;
    font-weight: 600;
    border-radius: 8px;
    padding: 0px 14px;
    font-size: 12px;
}}
QPushButton#send_btn:hover {{
    background-color: #F0C8A0;
}}
QPushButton#stop_btn {{
    background-color: #2A1919;
    color: {ERR_HEX};
    border: 1px solid #593030;
    font-weight: 600;
    border-radius: 8px;
    padding: 0px 14px;
    font-size: 12px;
}}
QPushButton#stop_btn:hover {{
    background-color: #382020;
}}
QPushButton#drawer_hdr {{
    background-color: transparent;
    border: none;
    text-align: left;
    padding: 6px 10px;
    font-size: 12px;
    color: {TEXT_2};
}}
QPushButton#drawer_hdr:hover {{
    color: {TEXT_1};
}}
QPushButton#starter_row {{
    background-color: transparent;
    border: 1px solid {BORDER};
    border-radius: 8px;
    padding: 10px 14px;
    text-align: left;
    color: {TEXT_2};
    font-size: 13px;
}}
QPushButton#starter_row:hover {{
    background-color: {SURFACE};
    border-color: #36363D;
    color: {TEXT_1};
}}
QPushButton#section_action {{
    color: {TEXT_3};
    font-size: 11px;
    padding: 2px 6px;
    border-radius: 4px;
}}
QPushButton#section_action:hover {{
    color: {TEXT_1};
    background-color: {SURFACE_HI};
}}
QPushButton#ws_all_btn {{
    text-align: left;
    padding: 6px 10px;
    border-radius: 6px;
    font-size: 12px;
    color: {TEXT_2};
}}
QPushButton#ws_all_btn[active="true"] {{
    background-color: {SURFACE_HI};
    color: {TEXT_1};
    border-left: 2px solid {ACCENT};
}}
QComboBox {{
    background-color: transparent;
    border: 1px solid transparent;
    border-radius: 6px;
    padding: 4px 8px;
    font-size: 12px;
    color: {TEXT_2};
}}
QComboBox:hover {{
    background-color: {SURFACE_HI};
    color: {TEXT_1};
}}
QComboBox::drop-down {{
    border: none;
    width: 14px;
}}
QComboBox QAbstractItemView {{
    background-color: {SURFACE};
    border: 1px solid {BORDER};
    selection-background-color: {SURFACE_HI};
    selection-color: {ACCENT};
    padding: 4px;
}}
QLineEdit#rail_filter {{
    background-color: {SURFACE};
    border: 1px solid {BORDER_SUBTLE};
    border-radius: 6px;
    padding: 4px 8px;
    font-size: 12px;
    color: {TEXT_1};
}}
QLineEdit#rail_filter:focus {{
    border-color: #3A3530;
}}
QListWidget#rail_list {{
    background: transparent;
    border: none;
    outline: 0;
}}
QListWidget#rail_list::item {{
    border-radius: 6px;
    padding: 6px 8px;
    margin: 1px 0px;
    color: {TEXT_2};
    font-size: 12px;
    border-left: 2px solid transparent;
}}
QListWidget#rail_list::item:hover {{
    background-color: {SURFACE};
    color: {TEXT_1};
}}
QListWidget#rail_list::item:selected {{
    background-color: {SURFACE_HI};
    color: {TEXT_1};
    border-left: 2px solid {ACCENT};
}}
QListWidget#slash_list {{
    background: transparent;
    border: none;
    outline: 0;
}}
QListWidget#slash_list::item {{
    border-radius: 6px;
    padding: 2px 6px;
    margin: 1px 4px;
}}
QListWidget#slash_list::item:selected {{
    background-color: {SURFACE_HI};
}}
QPlainTextEdit#composer_input {{
    background: transparent;
    border: none;
    font-size: 14px;
    padding: 8px 6px;
    selection-background-color: #423426;
    color: {TEXT_1};
}}
QPlainTextEdit#mono_view {{
    background-color: {CODE_BG};
    border: 1px solid {BORDER_SUBTLE};
    border-radius: 6px;
    font-family: {MONO_STACK};
    font-size: 11px;
    color: #D4D1CC;
    padding: 8px;
}}
QTextBrowser#md_view {{
    background: transparent;
    border: none;
    font-size: 14px;
    selection-background-color: #423426;
}}
QScrollArea#chat_scroll {{
    background-color: {BG};
    border: none;
}}
QScrollBar:vertical {{
    background: transparent;
    width: 6px;
    margin: 4px 1px;
}}
QScrollBar::handle:vertical {{
    background: #2A2A30;
    border-radius: 3px;
    min-height: 28px;
}}
QScrollBar::handle:vertical:hover {{
    background: #3E3E46;
}}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
    height: 0px;
}}
QProgressBar#ram_bar {{
    background-color: #1D1D22;
    border: none;
    border-radius: 2px;
    height: 3px;
}}
QProgressBar#ram_bar::chunk {{
    background-color: {ACCENT};
    border-radius: 2px;
}}
"""


def _read_self_rss_mb() -> float:
    try:
        for ln in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if ln.startswith("VmRSS:"):
                return round(int(ln.split()[1]) / 1024.0, 1)
    except (OSError, ValueError, IndexError):
        pass
    return 0.0


def _render_inline_md(text: str) -> str:
    """Escape HTML and format inline code, bold, italic, and links cleanly."""
    tokens: list[str] = []

    def _stash_code(m: re.Match[str]) -> str:
        idx = len(tokens)
        tokens.append(
            f'<span style="background-color:{SURFACE_HI};color:#E6DEC9;'
            f'font-family:{MONO_STACK};font-size:12px;">&nbsp;{html.escape(m.group(1))}&nbsp;</span>'
        )
        return f"\x00C{idx}\x00"

    # Stash inline code spans first so *, _, URLs inside backticks stay untouched.
    s = re.sub(r"`([^`\n]+)`", _stash_code, text)
    s = html.escape(s)
    # Links [label](url)
    s = re.sub(
        r"\[([^\]]+)\]\((https?://[^)\s]+)\)",
        lambda m: f'<a href="{m.group(2)}" style="color:{ACCENT};text-decoration:none;">{m.group(1)}</a>',
        s,
    )
    # Bold + italic
    s = re.sub(r"\*\*([^*]+)\*\*", lambda m: f'<span style="font-weight:600;color:{TEXT_1};">{m.group(1)}</span>', s)
    s = re.sub(r"(?<!\*)\*([^*\n]+)\*(?!\*)", r"<i>\1</i>", s)
    for idx, chip in enumerate(tokens):
        s = s.replace(f"\x00C{idx}\x00", chip)
    return s


def _render_markdown_html(raw: str) -> str:
    """Convert Markdown into crisp, quiet-luxury Qt RichText HTML (tables + code cards + rhythm)."""
    if not raw:
        return ""
    lines = raw.replace("\r\n", "\n").splitlines()
    out: list[str] = []
    i = 0
    n = len(lines)
    in_list: str | None = None

    def _close_list() -> None:
        nonlocal in_list
        if in_list == "ul":
            out.append("</ul>")
        elif in_list == "ol":
            out.append("</ol>")
        in_list = None

    while i < n:
        ln = lines[i]
        st = ln.strip()

        # Fenced code block
        if st.startswith("```"):
            _close_list()
            lang = html.escape(st[3:].strip() or "text")
            code_lines: list[str] = []
            i += 1
            while i < n and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i])
                i += 1
            if i < n:
                i += 1
            body = html.escape("\n".join(code_lines))
            out.append(
                f'<table width="100%" cellspacing="0" cellpadding="0" '
                f'style="margin:10px 0px;border:1px solid {BORDER};background-color:{CODE_BG};">'
                f'<tr><td style="padding:5px 12px;border-bottom:1px solid {BORDER_SUBTLE};'
                f'color:{TEXT_3};font-family:{MONO_STACK};font-size:11px;">{lang}</td></tr>'
                f'<tr><td style="padding:10px 12px;">'
                f'<pre style="margin:0;white-space:pre-wrap;font-family:{MONO_STACK};'
                f'font-size:12px;line-height:1.45;color:#DDD8D0;">{body}</pre>'
                f"</td></tr></table>"
            )
            continue

        # GFM Table
        if (
            "|" in st
            and i + 1 < n
            and re.fullmatch(r"\|?\s*:?-{2,}:?\s*(?:\|\s*:?-{2,}:?\s*)+\|?", lines[i + 1].strip())
        ):
            _close_list()
            hdr_cells = [c.strip() for c in st.strip("|").split("|")]
            i += 2
            rows_html: list[str] = []
            r_idx = 0
            while i < n and "|" in lines[i] and lines[i].strip():
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                bg = BG if r_idx % 2 == 0 else "#0E0E12"
                tds = "".join(
                    f'<td style="padding:6px 10px;border-bottom:1px solid {BORDER_SUBTLE};'
                    f'font-size:12px;color:{TEXT_1};">{_render_inline_md(c)}</td>'
                    for c in cells
                )
                rows_html.append(f'<tr style="background-color:{bg};">{tds}</tr>')
                i += 1
                r_idx += 1
            ths = "".join(
                f'<th align="left" style="padding:6px 10px;border-bottom:1px solid {BORDER};'
                f'background-color:{SURFACE};color:{TEXT_2};font-size:12px;font-weight:500;">'
                f"{_render_inline_md(h)}</th>"
                for h in hdr_cells
            )
            out.append(
                f'<table width="100%" cellspacing="0" cellpadding="0" '
                f'style="margin:10px 0px;border:1px solid {BORDER};">'
                f"<tr>{ths}</tr>{''.join(rows_html)}</table>"
            )
            continue

        # Blank line
        if not st:
            _close_list()
            i += 1
            continue

        # Horizontal rule
        if re.fullmatch(r"[-*_]{3,}", st):
            _close_list()
            out.append(f'<hr style="border:none;border-top:1px solid {BORDER_SUBTLE};margin:12px 0px;"/>')
            i += 1
            continue

        # Headings (quiet weights 500-600, modest scale)
        mh = re.match(r"^(#{1,4})\s+(.+)$", st)
        if mh:
            _close_list()
            lvl = len(mh.group(1))
            size = {1: 17, 2: 15, 3: 14, 4: 13}[lvl]
            top_m = 14 if out else 2
            out.append(
                f'<p style="margin:{top_m}px 0px 5px 0px;font-size:{size}px;'
                f'font-weight:600;color:{TEXT_1};">{_render_inline_md(mh.group(2).strip())}</p>'
            )
            i += 1
            continue

        # Blockquote
        if st.startswith(">"):
            _close_list()
            qtxt = _render_inline_md(st[1:].strip())
            out.append(
                f'<p style="margin:6px 0px;padding-left:10px;'
                f'border-left:2px solid {BORDER};color:{TEXT_2};font-size:13px;">{qtxt}</p>'
            )
            i += 1
            continue

        # Unordered list
        mu = re.match(r"^[-*•]\s+(.+)$", st)
        if mu:
            if in_list != "ul":
                _close_list()
                out.append('<ul style="margin:4px 0px 8px 0px;">')
                in_list = "ul"
            out.append(
                f'<li style="margin:3px 0px;font-size:14px;line-height:1.5;color:{TEXT_1};">'
                f"{_render_inline_md(mu.group(1))}</li>"
            )
            i += 1
            continue

        # Ordered list
        mo = re.match(r"^\d+[.)]\s+(.+)$", st)
        if mo:
            if in_list != "ol":
                _close_list()
                out.append('<ol style="margin:4px 0px 8px 0px;">')
                in_list = "ol"
            out.append(
                f'<li style="margin:3px 0px;font-size:14px;line-height:1.5;color:{TEXT_1};">'
                f"{_render_inline_md(mo.group(1))}</li>"
            )
            i += 1
            continue

        # Paragraph
        _close_list()
        para = [ln]
        i += 1
        while i < n and lines[i].strip() and not lines[i].strip().startswith(("```", "#", ">", "- ", "* ", "|")):
            if re.match(r"^\d+[.)]\s+", lines[i].strip()):
                break
            para.append(lines[i])
            i += 1
        joined = "<br/>".join(_render_inline_md(p) for p in para)
        out.append(
            f'<p style="margin:4px 0px 8px 0px;font-size:14px;line-height:1.55;color:{TEXT_1};">{joined}</p>'
        )

    _close_list()
    return f'<div style="color:{TEXT_1};font-size:14px;line-height:1.55;">' + "".join(out) + "</div>"


def _escape_diff_html(raw: str) -> str:
    rows: list[str] = []
    for ln in (raw or "").splitlines():
        esc = html.escape(ln)
        if ln.startswith("+") and not ln.startswith("+++"):
            rows.append(f'<span style="color:{OK_HEX};">{esc}</span>')
        elif ln.startswith("-") and not ln.startswith("---"):
            rows.append(f'<span style="color:{ERR_HEX};">{esc}</span>')
        elif ln.startswith("@@") or ln.startswith("[VERIFY_READBACK") or ln.startswith("[SAFE_VERSION_CHECK"):
            rows.append(f'<span style="color:{ACCENT};">{esc}</span>')
        elif ln.startswith("$ ") or ln.startswith("exit_code:"):
            rows.append(f'<span style="color:{TEXT_2};">{esc}</span>')
        else:
            rows.append(f'<span style="color:#CFCBC4;">{esc}</span>')
    return (
        f'<pre style="margin:0;white-space:pre-wrap;font-family:{MONO_STACK};'
        f'font-size:11px;line-height:1.45;">' + "\n".join(rows) + "</pre>"
    )


class ComposerEdit(QPlainTextEdit):
    """Compact auto-growing composer with slash-palette navigation hooks."""

    submitted = Signal()
    stop_requested = Signal()
    slash_nav = Signal(int)
    slash_complete = Signal()
    focus_changed = Signal(bool)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("composer_input")
        self.setPlaceholderText("Message Baymax, or type / for commands")
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setFixedHeight(40)
        self._slash_open = False
        self.document().contentsChanged.connect(self._auto_resize)

    def set_slash_open(self, open_: bool) -> None:
        self._slash_open = open_

    def _auto_resize(self) -> None:
        blocks = max(1, self.document().blockCount())
        doc_h = int(self.document().size().height()) + 12
        target_h = max(40, min(152, max(doc_h, 24 + blocks * 18 if blocks > 1 else 40)))
        self.setFixedHeight(target_h)
        self.setVerticalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAsNeeded if doc_h > 152 else Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )

    def focusInEvent(self, event: Any) -> None:
        self.focus_changed.emit(True)
        super().focusInEvent(event)

    def focusOutEvent(self, event: Any) -> None:
        self.focus_changed.emit(False)
        super().focusOutEvent(event)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        key = event.key()
        if self._slash_open:
            if key == Qt.Key.Key_Up:
                self.slash_nav.emit(-1)
                return
            if key == Qt.Key.Key_Down:
                self.slash_nav.emit(1)
                return
            if key == Qt.Key.Key_Tab:
                self.slash_complete.emit()
                return
        if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and not (
            event.modifiers() & Qt.KeyboardModifier.ShiftModifier
        ):
            self.submitted.emit()
            return
        if key == Qt.Key.Key_Escape:
            self.stop_requested.emit()
            return
        super().keyPressEvent(event)


class CollapsibleRow(QFrame):
    """Quiet, strictly left-aligned collapsible drawer for reasoning or tool outputs."""

    def __init__(
        self,
        label: str,
        *,
        status_color: str = TEXT_3,
        badge: str = "",
        expanded: bool = False,
        mono: bool = True,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("tool_row_card")
        self._label = label
        self._badge = badge
        self._status_color = status_color
        self._expanded = expanded
        self._mono = mono

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)

        self.hdr_btn = QPushButton()
        self.hdr_btn.setObjectName("drawer_hdr")
        self.hdr_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.hdr_btn.clicked.connect(self._toggle)
        lay.addWidget(self.hdr_btn)

        self.body_wrap = QFrame()
        self.body_wrap.setStyleSheet(f"background-color: {CODE_BG}; border-top: 1px solid {BORDER_SUBTLE}; border-bottom-left-radius: 8px; border-bottom-right-radius: 8px;")
        bl = QVBoxLayout(self.body_wrap)
        bl.setContentsMargins(10, 8, 10, 8)
        bl.setSpacing(0)

        self.body_view = QTextBrowser()
        self.body_view.setReadOnly(True)
        self.body_view.setOpenExternalLinks(True)
        self.body_view.setFrameShape(QFrame.Shape.NoFrame)
        self.body_view.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.body_view.setStyleSheet(
            f"background: transparent; border: none; "
            + (f"font-family: {MONO_STACK}; font-size: 11px; color: #CFCBC4;" if mono else f"font-size: 12px; color: {TEXT_2};")
        )
        self.body_view.setFixedHeight(44)
        bl.addWidget(self.body_view)
        self.body_wrap.setVisible(expanded)
        lay.addWidget(self.body_wrap)
        self._render_header()

    def _render_header(self) -> None:
        arrow = "▾" if self._expanded else "▸"
        dot = "●" if self._badge else "·"
        parts = [f"{arrow}  {dot}  {self._label}"]
        if self._badge:
            parts.append(f"  ·  {self._badge}")
        self.hdr_btn.setText("".join(parts))
        self.hdr_btn.setStyleSheet(
            f"QPushButton {{ background: transparent; border: none; text-align: left; "
            f"padding: 7px 10px; font-size: 12px; color: {self._status_color}; "
            f"font-family: {MONO_STACK if self._mono else 'Inter, sans-serif'}; }} "
            f"QPushButton:hover {{ color: {TEXT_1}; }}"
        )

    def _toggle(self) -> None:
        self._expanded = not self._expanded
        self.body_wrap.setVisible(self._expanded)
        self._render_header()
        if self._expanded:
            self._fit_height()

    def update_header(self, label: str, *, badge: str | None = None, status_color: str | None = None) -> None:
        self._label = label
        if badge is not None:
            self._badge = badge
        if status_color is not None:
            self._status_color = status_color
        self._render_header()

    def set_plain(self, text: str) -> None:
        self.body_view.setPlainText(text)
        self._fit_height()

    def set_diff_html(self, raw: str) -> None:
        self.body_view.setHtml(_escape_diff_html(raw))
        self._fit_height()

    def _fit_height(self) -> None:
        w = max(280, self.width() - 32)
        self.body_view.document().setTextWidth(w)
        h = int(self.body_view.document().size().height()) + 12
        self.body_view.setFixedHeight(max(36, min(280, h)))


class MarkdownBlock(QTextBrowser):
    """Borderless auto-height Markdown renderer seated straight on the canvas."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("md_view")
        self.setReadOnly(True)
        self.setOpenExternalLinks(True)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._raw = ""
        self._render_timer = QTimer(self)
        self._render_timer.setSingleShot(True)
        self._render_timer.setInterval(24)
        self._render_timer.timeout.connect(self._flush_render)

    def set_markdown(self, text: str) -> None:
        self._raw = text
        self._flush_render()

    def append_chunk(self, chunk: str) -> None:
        self._raw += chunk
        if not self._render_timer.isActive():
            self._render_timer.start()

    def flush(self) -> None:
        if self._render_timer.isActive():
            self._render_timer.stop()
        self._flush_render()

    def _flush_render(self) -> None:
        self.setHtml(_render_markdown_html(self._raw))
        self.refit()

    def refit(self) -> None:
        w = max(280, self.viewport().width() or self.width())
        self.document().setTextWidth(w)
        h = int(self.document().size().height()) + 10
        self.setFixedHeight(max(24, h))

    def resizeEvent(self, event: Any) -> None:
        super().resizeEvent(event)
        if self._raw:
            self.refit()

    @property
    def raw_text(self) -> str:
        return self._raw


class AssistantTurnBlock(QWidget):
    """Editorial, box-free assistant response sitting cleanly inside the 780px column."""

    copy_requested = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.lay = QVBoxLayout(self)
        self.lay.setContentsMargins(0, 4, 0, 8)
        self.lay.setSpacing(8)

        hdr_row = QHBoxLayout()
        hdr_row.setContentsMargins(0, 0, 0, 0)
        name_lbl = QLabel("Baymax")
        name_lbl.setStyleSheet(f"color: {TEXT_1}; font-size: 12px; font-weight: 600;")
        hdr_row.addWidget(name_lbl)
        hdr_row.addStretch(1)
        copy_btn = QPushButton("Copy")
        copy_btn.setObjectName("section_action")
        copy_btn.clicked.connect(self._on_copy)
        hdr_row.addWidget(copy_btn)
        self.lay.addLayout(hdr_row)

        self._think_row: CollapsibleRow | None = None
        self._think_buf = ""
        self._md_block: MarkdownBlock | None = None
        self._all_prose: list[str] = []
        self._live_tool: CollapsibleRow | None = None
        self._live_tool_buf = ""
        self._meta_lbl: QLabel | None = None

    def _on_copy(self) -> None:
        if self._md_block is not None:
            self._md_block.flush()
        full = "\n\n".join(p for p in self._all_prose if p.strip()).strip()
        if full:
            self.copy_requested.emit(full)

    def add_reasoning(self, chunk: str, *, show_expanded: bool) -> None:
        if self._think_row is None:
            self._think_row = CollapsibleRow(
                "Reasoning",
                status_color=TEXT_2,
                expanded=show_expanded,
                mono=False,
            )
            self.lay.addWidget(self._think_row)
        self._think_buf += chunk
        self._think_row.update_header(f"Reasoning · {len(self._think_buf)} chars")
        self._think_row.set_plain(self._think_buf)

    def add_tool_delta(self, ev: dict[str, Any]) -> None:
        name = str(ev.get("name") or "tool")
        path = str(ev.get("path") or "")
        lines = int(ev.get("lines") or 0)
        chunk = str(ev.get("chunk") or "")
        short = Path(path).name if path else ""
        label = name + (f" · {short}" if short else "") + (f" ({lines} lines)" if lines else "")
        if self._live_tool is None:
            self._live_tool = CollapsibleRow(
                label,
                status_color=ACCENT,
                badge="running",
                expanded=bool(chunk),
                mono=True,
            )
            self.lay.addWidget(self._live_tool)
        else:
            self._live_tool.update_header(label, badge="running", status_color=ACCENT)
        if chunk:
            self._live_tool_buf += chunk
            self._live_tool.set_diff_html(self._live_tool_buf[-4000:])

    def add_tool_result(self, ev: dict[str, Any]) -> None:
        ok = bool(ev.get("ok"))
        summary = str(ev.get("summary") or ("ok" if ok else "failed"))
        headline = str(ev.get("headline") or ev.get("name") or "tool")
        preview = str(ev.get("preview") or "").strip()
        output = str(ev.get("output") or "").strip()
        body = f"{preview}\n\n{output}".strip() if preview else output
        color = OK_HEX if ok else ERR_HEX
        if self._live_tool is not None:
            row = self._live_tool
            self._live_tool = None
            self._live_tool_buf = ""
            row.update_header(headline, badge=summary, status_color=color)
        else:
            row = CollapsibleRow(headline, status_color=color, badge=summary, expanded=not ok, mono=True)
            self.lay.addWidget(row)
        row.set_diff_html(body or "(no output)")

    def add_content(self, chunk: str) -> None:
        if self._md_block is None:
            self._md_block = MarkdownBlock()
            self.lay.addWidget(self._md_block)
            self._all_prose.append("")
        self._all_prose[-1] += chunk
        self._md_block.append_chunk(chunk)

    def set_meta(self, text: str) -> None:
        if self._md_block is not None:
            self._md_block.flush()
        if self._meta_lbl is None:
            self._meta_lbl = QLabel(text)
            self._meta_lbl.setWordWrap(True)
            self._meta_lbl.setStyleSheet(
                f"color: {TEXT_3}; font-family: {MONO_STACK}; font-size: 11px; padding-top: 2px;"
            )
            self.lay.addWidget(self._meta_lbl)
        else:
            self._meta_lbl.setText(text)
        # Seal active prose/think slots so a follow-up step renders chronologically below.
        self._md_block = None
        self._think_row = None
        self._think_buf = ""


class SlashPalettePopup(QFrame):
    """Floating `/` slash-command picker shown directly above the composer."""

    command_chosen = Signal(str, bool)  # (cmd_token, run_immediately)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("slash_popup")
        self.setVisible(False)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 6, 0, 6)
        lay.setSpacing(4)

        hdr = QLabel("  Commands  ·  Tab to fill  ·  Enter to run  ·  Esc to close")
        hdr.setStyleSheet(f"color: {TEXT_3}; font-size: 11px; padding: 2px 10px 4px 10px;")
        lay.addWidget(hdr)

        self.list_w = QListWidget()
        self.list_w.setObjectName("slash_list")
        self.list_w.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.list_w.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.list_w.setMaximumHeight(248)
        self.list_w.itemClicked.connect(self._on_item_click)
        lay.addWidget(self.list_w)
        self._matches: list[tuple[str, str, str, str]] = []

    def update_filter(self, raw_text: str) -> bool:
        """Filter commands against text beginning with `/`. Returns True when popup should be visible."""
        if not raw_text.startswith("/") or "\n" in raw_text:
            self.setVisible(False)
            return False
        head = raw_text.split()[0].lower() if raw_text.strip() else "/"
        if " " in raw_text:
            self.setVisible(False)
            return False
        q = head[1:]
        if not q:
            hits = list(SLASH_COMMANDS)
        else:
            starts = [c for c in SLASH_COMMANDS if c[0][1:].startswith(q)]
            contains = [c for c in SLASH_COMMANDS if q in c[0][1:] or q in c[3].lower()]
            seen: set[str] = set()
            hits = []
            for item in starts + contains:
                if item[0] not in seen:
                    seen.add(item[0])
                    hits.append(item)
        self._matches = hits[:16]
        self.list_w.clear()
        for cmd, syntax, cat, desc in self._matches:
            row_w = QWidget()
            rl = QHBoxLayout(row_w)
            rl.setContentsMargins(6, 3, 6, 3)
            rl.setSpacing(10)
            c_lbl = QLabel(cmd)
            c_lbl.setFixedWidth(104)
            c_lbl.setStyleSheet(f"color: {ACCENT}; font-family: {MONO_STACK}; font-size: 12px; font-weight: 500; background: transparent;")
            d_lbl = QLabel(desc)
            d_lbl.setStyleSheet(f"color: {TEXT_2}; font-size: 12px; background: transparent;")
            s_lbl = QLabel(cat)
            s_lbl.setStyleSheet(f"color: {TEXT_3}; font-size: 10px; background: transparent;")
            rl.addWidget(c_lbl)
            rl.addWidget(d_lbl, 1)
            rl.addWidget(s_lbl)
            it = QListWidgetItem()
            it.setData(Qt.ItemDataRole.UserRole, cmd)
            it.setToolTip(syntax)
            it.setSizeHint(QSize(0, 34))
            self.list_w.addItem(it)
            self.list_w.setItemWidget(it, row_w)
        if self._matches:
            self.list_w.setCurrentRow(0)
            self.setFixedHeight(min(308, 42 + len(self._matches) * 36))
            self.setVisible(True)
            return True
        self.setVisible(False)
        return False

    def move_selection(self, delta: int) -> None:
        cnt = self.list_w.count()
        if cnt == 0:
            return
        cur = max(0, self.list_w.currentRow())
        self.list_w.setCurrentRow((cur + delta) % cnt)

    def current_command(self) -> str | None:
        it = self.list_w.currentItem()
        return str(it.data(Qt.ItemDataRole.UserRole)) if it is not None else None

    def _on_item_click(self, item: QListWidgetItem) -> None:
        cmd = str(item.data(Qt.ItemDataRole.UserRole) or "")
        if cmd:
            needs_arg = cmd in ("/project", "/cwd", "/btw", "/tdd", "/build", "/kb", "/map", "/screen", "/mode", "/thinking", "/sandbox", "/temp", "/plan", "/profile")
            self.command_chosen.emit(cmd, not needs_arg)


class BaymaxMainWindow(QMainWindow):
    """Calibrated dark native Qt6 workstation window for Baymax."""

    def __init__(self, args: argparse.Namespace, repo_root: Path) -> None:
        super().__init__()
        self.args = args
        self.repo_root = repo_root
        self.setWindowTitle("Baymax")
        self.resize(1240, 820)
        self.setMinimumSize(880, 560)

        self._running = False
        self._online = False
        self._backend_rss_mb = 0.0
        self._show_thinking = True
        self._pending_approval_id: str | None = None
        self._active_turn: AssistantTurnBlock | None = None
        self._proc_buf = b""
        self._syncing_combos = False
        self._all_convs: list[dict[str, Any]] = []
        self._active_ws_path = ""
        self._active_ws_mode = "system"
        self._active_sid = ""

        self._build_ui()
        self._start_backend()

        self._poll_timer = QTimer(self)
        self._poll_timer.setInterval(3500)
        self._poll_timer.timeout.connect(self._on_poll_tick)
        self._poll_timer.start()

    # --- UI construction ---

    def _build_ui(self) -> None:
        root = QWidget()
        root.setObjectName("root")
        self.setCentralWidget(root)
        outer = QHBoxLayout(root)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # ---- Left Rail (252px) ----
        self.rail = QFrame()
        self.rail.setObjectName("rail")
        self.rail.setFixedWidth(252)
        rl = QVBoxLayout(self.rail)
        rl.setContentsMargins(12, 16, 12, 12)
        rl.setSpacing(12)

        # Brand + engine status
        brand_row = QHBoxLayout()
        brand_row.setSpacing(8)
        mark = QLabel("●")
        mark.setStyleSheet(f"color: {ACCENT}; font-size: 10px;")
        brand_row.addWidget(mark)
        brand_lbl = QLabel("Baymax")
        brand_lbl.setStyleSheet(f"color: {TEXT_1}; font-size: 15px; font-weight: 600;")
        brand_row.addWidget(brand_lbl)
        brand_row.addStretch(1)
        self.status_lbl = QLabel("Offline")
        self.status_lbl.setStyleSheet(f"color: {TEXT_3}; font-size: 11px;")
        brand_row.addWidget(self.status_lbl)
        rl.addLayout(brand_row)

        new_btn = QPushButton("+  New chat")
        new_btn.setObjectName("ghost_btn")
        new_btn.setStyleSheet(
            f"QPushButton {{ background-color: {SURFACE}; border: 1px solid {BORDER}; "
            f"color: {TEXT_1}; padding: 7px 12px; border-radius: 8px; text-align: left; font-size: 12px; font-weight: 500; }} "
            f"QPushButton:hover {{ background-color: {SURFACE_HI}; border-color: #36363D; }}"
        )
        new_btn.clicked.connect(lambda: self._send_cmd({"cmd": "new_chat"}))
        rl.addWidget(new_btn)

        # Projects section
        proj_hdr = QHBoxLayout()
        proj_hdr.setSpacing(4)
        p_lbl = QLabel("Projects")
        p_lbl.setStyleSheet(f"color: {TEXT_3}; font-size: 11px; font-weight: 500; padding-left: 4px;")
        proj_hdr.addWidget(p_lbl)
        proj_hdr.addStretch(1)
        btn_scr = QPushButton("+ Scratch")
        btn_scr.setObjectName("section_action")
        btn_scr.setToolTip("Create isolated scratch project")
        btn_scr.clicked.connect(lambda: self._send_cmd({"cmd": "switch_workspace", "kind": "scratch"}))
        btn_open = QPushButton("Open")
        btn_open.setObjectName("section_action")
        btn_open.setToolTip("Open an existing project folder")
        btn_open.clicked.connect(self._pick_project)
        proj_hdr.addWidget(btn_scr)
        proj_hdr.addWidget(btn_open)
        rl.addLayout(proj_hdr)

        proj_box = QVBoxLayout()
        proj_box.setSpacing(2)
        self.ws_all_btn = QPushButton("All-chat (system)")
        self.ws_all_btn.setObjectName("ws_all_btn")
        self.ws_all_btn.setProperty("active", True)
        self.ws_all_btn.clicked.connect(lambda: self._send_cmd({"cmd": "switch_workspace", "kind": "all"}))
        proj_box.addWidget(self.ws_all_btn)

        self.proj_list = QListWidget()
        self.proj_list.setObjectName("rail_list")
        self.proj_list.setMaximumHeight(168)
        self.proj_list.itemClicked.connect(self._on_proj_clicked)
        self.proj_list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.proj_list.customContextMenuRequested.connect(self._on_proj_menu)
        proj_box.addWidget(self.proj_list)

        self.proj_empty_lbl = QLabel("No project folders yet")
        self.proj_empty_lbl.setStyleSheet(f"color: {TEXT_3}; font-size: 11px; padding: 2px 10px;")
        proj_box.addWidget(self.proj_empty_lbl)
        rl.addLayout(proj_box)

        # Conversations section
        c_lbl = QLabel("Chats")
        c_lbl.setStyleSheet(f"color: {TEXT_3}; font-size: 11px; font-weight: 500; padding-left: 4px;")
        rl.addWidget(c_lbl)

        self.chat_filter = QLineEdit()
        self.chat_filter.setObjectName("rail_filter")
        self.chat_filter.setPlaceholderText("Filter chats")
        self.chat_filter.textChanged.connect(self._render_conv_list)
        rl.addWidget(self.chat_filter)

        self.conv_list = QListWidget()
        self.conv_list.setObjectName("rail_list")
        self.conv_list.itemClicked.connect(self._on_conv_clicked)
        self.conv_list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.conv_list.customContextMenuRequested.connect(self._on_conv_menu)
        rl.addWidget(self.conv_list, 1)

        # Bottom quiet telemetry strip
        tel = QFrame()
        tel.setObjectName("telemetry_card")
        tl = QVBoxLayout(tel)
        tl.setContentsMargins(4, 10, 4, 2)
        tl.setSpacing(6)
        tel_top = QHBoxLayout()
        self.model_lbl = QLabel("baymax_v1_35b")
        self.model_lbl.setStyleSheet(f"color: {TEXT_2}; font-family: {MONO_STACK}; font-size: 11px;")
        tel_top.addWidget(self.model_lbl)
        tel_top.addStretch(1)
        self.engine_btn = QPushButton("Start")
        self.engine_btn.setObjectName("section_action")
        self.engine_btn.clicked.connect(self._on_engine_toggle)
        tel_top.addWidget(self.engine_btn)
        tl.addLayout(tel_top)

        self.ram_bar = QProgressBar()
        self.ram_bar.setObjectName("ram_bar")
        self.ram_bar.setRange(0, 125)
        self.ram_bar.setValue(0)
        self.ram_bar.setTextVisible(False)
        tl.addWidget(self.ram_bar)

        self.tel_stats_lbl = QLabel("Engine 0.0 GiB · UI — MB")
        self.tel_stats_lbl.setWordWrap(True)
        self.tel_stats_lbl.setStyleSheet(f"color: {TEXT_3}; font-family: {MONO_STACK}; font-size: 10px;")
        tl.addWidget(self.tel_stats_lbl)
        rl.addWidget(tel)
        outer.addWidget(self.rail)

        # ---- Main column ----
        main_col = QVBoxLayout()
        main_col.setContentsMargins(0, 0, 0, 0)
        main_col.setSpacing(0)

        # Quiet 48px top header
        topbar = QFrame()
        topbar.setObjectName("topbar")
        topbar.setFixedHeight(48)
        tb = QHBoxLayout(topbar)
        tb.setContentsMargins(20, 0, 16, 0)
        tb.setSpacing(6)

        self.title_lbl = QLabel("New chat")
        self.title_lbl.setStyleSheet(f"color: {TEXT_1}; font-size: 13px; font-weight: 500;")
        tb.addWidget(self.title_lbl)

        self.ws_badge = QLabel("system")
        self.ws_badge.setStyleSheet(
            f"color: {TEXT_3}; font-family: {MONO_STACK}; font-size: 11px; padding-left: 8px;"
        )
        tb.addWidget(self.ws_badge)
        tb.addStretch(1)

        self.think_combo = QComboBox()
        for label, val in (
            ("Auto think", "auto"),
            ("No think", "off"),
            ("Low", "low"),
            ("Medium", "medium"),
            ("High", "high"),
            ("XHigh", "xhigh"),
        ):
            self.think_combo.addItem(label, val)
        self.think_combo.currentIndexChanged.connect(self._on_think_changed)
        tb.addWidget(self.think_combo)

        self.mode_combo = QComboBox()
        for label, val in (
            ("Ask", "ask"),
            ("Auto-read", "auto-read"),
            ("Auto-edit", "auto-edit"),
            ("Yolo", "yolo"),
        ):
            self.mode_combo.addItem(label, val)
        self.mode_combo.setCurrentIndex(1)
        self.mode_combo.currentIndexChanged.connect(self._on_mode_changed)
        tb.addWidget(self.mode_combo)

        actions_btn = QPushButton("Actions ▾")
        actions_btn.clicked.connect(self._on_actions_menu)
        tb.addWidget(actions_btn)
        main_col.addWidget(topbar)

        # ---- Stacked center viewport: NEVER overlaps welcome screen & chat ----
        self.viewport_stack = QStackedWidget()

        # Page 0: Calm, asymmetric welcome screen
        welcome_page = QWidget()
        welcome_page.setStyleSheet(f"background-color: {BG};")
        wp_outer = QHBoxLayout(welcome_page)
        wp_outer.addStretch(1)
        wp_col = QWidget()
        wp_col.setMaximumWidth(640)
        wl = QVBoxLayout(wp_col)
        wl.setContentsMargins(24, 0, 24, 48)
        wl.setSpacing(12)
        wl.addStretch(2)

        w_title = QLabel("Baymax")
        w_title.setStyleSheet(f"color: {TEXT_1}; font-size: 28px; font-weight: 500;")
        wl.addWidget(w_title)
        w_sub = QLabel("Local 35B assistant on your Fedora machine. Type / for commands, or pick a workspace on the left.")
        w_sub.setWordWrap(True)
        w_sub.setStyleSheet(f"color: {TEXT_2}; font-size: 14px;")
        wl.addWidget(w_sub)

        wl.addSpacing(12)
        starters = [
            "Check my laptop RAM, CPU load, and free disk space",
            "List installed Flatpak apps with versions and install dates",
            "Inspect the active project folder and map key modules",
            "Research recent open-weight coding models",
        ]
        for s in starters:
            btn = QPushButton(s)
            btn.setObjectName("starter_row")
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda _=False, p=s: self._submit_text(p))
            wl.addWidget(btn)
        wl.addStretch(3)
        wp_outer.addWidget(wp_col, 3)
        wp_outer.addStretch(1)
        self.viewport_stack.addWidget(welcome_page)

        # Page 1: Scrollable conversation column (max 780px centered reading width)
        self.scroll = QScrollArea()
        self.scroll.setObjectName("chat_scroll")
        self.scroll.setWidgetResizable(True)
        chat_bg = QWidget()
        chat_bg.setStyleSheet(f"background-color: {BG};")
        center_row = QHBoxLayout(chat_bg)
        center_row.setContentsMargins(24, 24, 24, 24)
        center_row.addStretch(1)
        self.chat_col_w = QWidget()
        self.chat_col_w.setMinimumWidth(520)
        self.chat_col_w.setMaximumWidth(800)
        self.chat_col_w.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.chat_lay = QVBoxLayout(self.chat_col_w)
        self.chat_lay.setContentsMargins(0, 0, 0, 0)
        self.chat_lay.setSpacing(16)
        self.chat_lay.addStretch(1)
        center_row.addWidget(self.chat_col_w, 10)
        center_row.addStretch(1)
        self.scroll.setWidget(chat_bg)
        self.viewport_stack.addWidget(self.scroll)

        self.viewport_stack.setCurrentIndex(0)
        main_col.addWidget(self.viewport_stack, 1)

        # ---- Bottom dock: approval card, slash popup, compact composer ----
        comp_wrap = QFrame()
        comp_wrap.setObjectName("composer_wrap")
        cw_outer = QHBoxLayout(comp_wrap)
        cw_outer.setContentsMargins(24, 4, 24, 16)
        cw_outer.addStretch(1)

        dock_col = QWidget()
        dock_col.setMaximumWidth(800)
        dock_col.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        dl = QVBoxLayout(dock_col)
        dl.setContentsMargins(0, 0, 0, 0)
        dl.setSpacing(8)

        # Permission approval card
        self.approval_card = QFrame()
        self.approval_card.setObjectName("approval_card")
        self.approval_card.setVisible(False)
        al = QVBoxLayout(self.approval_card)
        al.setContentsMargins(14, 10, 14, 10)
        al.setSpacing(8)
        self.approval_title = QLabel("Permission needed")
        self.approval_title.setStyleSheet(f"color: {ACCENT}; font-size: 12px; font-weight: 600;")
        al.addWidget(self.approval_title)
        self.approval_body = QPlainTextEdit()
        self.approval_body.setObjectName("mono_view")
        self.approval_body.setReadOnly(True)
        self.approval_body.setMaximumHeight(120)
        al.addWidget(self.approval_body)
        ab_row = QHBoxLayout()
        ab_row.addStretch(1)
        b_deny = QPushButton("Deny")
        b_deny.clicked.connect(lambda: self._resolve_approval("deny"))
        b_always = QPushButton("Allow session")
        b_always.clicked.connect(lambda: self._resolve_approval("always"))
        b_once = QPushButton("Allow once")
        b_once.setObjectName("send_btn")
        b_once.setFixedHeight(28)
        b_once.clicked.connect(lambda: self._resolve_approval("once"))
        ab_row.addWidget(b_deny)
        ab_row.addWidget(b_always)
        ab_row.addWidget(b_once)
        al.addLayout(ab_row)
        dl.addWidget(self.approval_card)

        # Floating `/` command palette
        self.slash_popup = SlashPalettePopup()
        self.slash_popup.command_chosen.connect(self._on_slash_chosen)
        dl.addWidget(self.slash_popup)

        # Status ticker
        self.ticker_lbl = QLabel("")
        self.ticker_lbl.setStyleSheet(f"color: {TEXT_3}; font-family: {MONO_STACK}; font-size: 11px; padding-left: 4px;")
        self.ticker_lbl.setVisible(False)
        dl.addWidget(self.ticker_lbl)

        # Compact composer box (starts ~52px tall)
        self.comp_box = QFrame()
        self.comp_box.setObjectName("composer_box")
        self.comp_box.setProperty("focused", False)
        bx = QHBoxLayout(self.comp_box)
        bx.setContentsMargins(10, 6, 8, 6)
        bx.setSpacing(8)

        slash_btn = QPushButton("/")
        slash_btn.setToolTip("Open slash commands")
        slash_btn.setFixedSize(26, 26)
        slash_btn.setStyleSheet(
            f"QPushButton {{ color: {TEXT_3}; border: 1px solid {BORDER}; border-radius: 6px; "
            f"font-family: {MONO_STACK}; font-size: 12px; padding: 0px; }} "
            f"QPushButton:hover {{ color: {ACCENT}; border-color: {ACCENT}; }}"
        )
        slash_btn.clicked.connect(self._toggle_slash_hint)
        bx.addWidget(slash_btn, 0, Qt.AlignmentFlag.AlignBottom)

        self.composer = ComposerEdit()
        self.composer.textChanged.connect(self._on_composer_changed)
        self.composer.submitted.connect(self._on_send_or_stop)
        self.composer.stop_requested.connect(self._on_escape)
        self.composer.slash_nav.connect(self.slash_popup.move_selection)
        self.composer.slash_complete.connect(self._on_slash_tab)
        self.composer.focus_changed.connect(self._on_composer_focus)
        bx.addWidget(self.composer, 1)

        self.send_btn = QPushButton("Send")
        self.send_btn.setObjectName("send_btn")
        self.send_btn.setFixedHeight(32)
        self.send_btn.clicked.connect(self._on_send_or_stop)
        bx.addWidget(self.send_btn, 0, Qt.AlignmentFlag.AlignBottom)
        dl.addWidget(self.comp_box)

        hint_lbl = QLabel("Enter to send  ·  Shift+Enter newline  ·  / commands  ·  Esc stop")
        hint_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        hint_lbl.setStyleSheet(f"color: {TEXT_3}; font-size: 10px;")
        dl.addWidget(hint_lbl)

        cw_outer.addWidget(dock_col, 10)
        cw_outer.addStretch(1)
        main_col.addWidget(comp_wrap)

        outer.addLayout(main_col, 1)

    # --- Backend subprocess IPC ---

    def _start_backend(self) -> None:
        self.proc = QProcess(self)
        env = QProcessEnvironment.systemEnvironment()
        src_dir = str(self.repo_root / "src")
        old_pp = env.value("PYTHONPATH", "")
        env.insert("PYTHONPATH", f"{src_dir}:{old_pp}" if old_pp else src_dir)
        env.insert("PYTHONUNBUFFERED", "1")
        self.proc.setProcessEnvironment(env)
        self.proc.setWorkingDirectory(str(self.repo_root))

        venv_py = self.repo_root / ".venv" / "bin" / "python"
        py_bin = str(venv_py if venv_py.is_file() else Path(sys.executable))
        b_args = [
            "-m",
            "local_ai.gui_backend",
            "--url",
            self.args.url,
            "--api-key",
            self.args.api_key,
            "--cwd",
            str(Path(self.args.cwd).resolve()),
            "--thinking",
            self.args.thinking,
            "--mode",
            self.args.mode,
            "--profile",
            self.args.profile,
        ]
        if self.args.model:
            b_args.extend(["--model", self.args.model])
        if self.args.project:
            b_args.extend(["--project", str(self.args.project)])
        if self.args.scratch:
            b_args.append("--scratch")
        if self.args.all_chat:
            b_args.append("--all-chat")
        if self.args.no_auto_start:
            b_args.append("--no-auto-start")
        if self.args.keep_daemon:
            b_args.append("--keep-daemon")

        self.proc.readyReadStandardOutput.connect(self._on_backend_stdout)
        self.proc.readyReadStandardError.connect(self._on_backend_stderr)
        self.proc.finished.connect(self._on_backend_exit)
        self.proc.start(py_bin, b_args)

    def _send_cmd(self, obj: dict[str, Any]) -> None:
        if self.proc.state() == QProcess.ProcessState.Running:
            self.proc.write((json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8"))

    def _on_backend_stdout(self) -> None:
        self._proc_buf += bytes(self.proc.readAllStandardOutput())
        while b"\n" in self._proc_buf:
            line, self._proc_buf = self._proc_buf.split(b"\n", 1)
            txt = line.decode("utf-8", errors="replace").strip()
            if not txt:
                continue
            try:
                ev = json.loads(txt)
            except ValueError:
                continue
            if isinstance(ev, dict):
                self._handle_event(ev)

    def _on_backend_stderr(self) -> None:
        err = bytes(self.proc.readAllStandardError()).decode("utf-8", errors="replace").strip()
        if err and ("Traceback" in err or "Error" in err):
            self._add_note(err[-500:], style="err")

    def _on_backend_exit(self) -> None:
        self.status_lbl.setText("Stopped")
        self.status_lbl.setStyleSheet(f"color: {ERR_HEX}; font-size: 11px;")

    def _on_poll_tick(self) -> None:
        self._update_ram_label()
        if not self._running:
            self._send_cmd({"cmd": "refresh_status"})

    # --- Event handling & rendering ---

    def _clear_chat_widgets(self) -> None:
        while self.chat_lay.count() > 1:
            it = self.chat_lay.takeAt(0)
            w = it.widget()
            if w is not None:
                w.deleteLater()
        self._active_turn = None

    def _scroll_bottom(self) -> None:
        QTimer.singleShot(20, lambda: self.scroll.verticalScrollBar().setValue(self.scroll.verticalScrollBar().maximum()))

    def _add_user_card(self, text: str) -> None:
        self.viewport_stack.setCurrentIndex(1)
        row = QWidget()
        rl = QHBoxLayout(row)
        rl.setContentsMargins(0, 4, 0, 0)
        rl.addStretch(1)
        card = QFrame()
        card.setObjectName("user_bubble")
        card.setMaximumWidth(560)
        card.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Preferred)
        cl = QVBoxLayout(card)
        cl.setContentsMargins(14, 10, 14, 10)
        lbl = QLabel(text)
        lbl.setWordWrap(len(text) > 58)
        lbl.setMaximumWidth(560)
        lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        lbl.setStyleSheet(f"font-size: 14px; color: {TEXT_1}; background: transparent;")
        cl.addWidget(lbl)
        rl.addWidget(card)
        self.chat_lay.insertWidget(self.chat_lay.count() - 1, row)
        self._active_turn = None
        self._scroll_bottom()

    def _ensure_assistant_turn(self) -> AssistantTurnBlock:
        self.viewport_stack.setCurrentIndex(1)
        if self._active_turn is None:
            turn = AssistantTurnBlock()
            turn.copy_requested.connect(self._copy_to_clipboard)
            self.chat_lay.insertWidget(self.chat_lay.count() - 1, turn)
            self._active_turn = turn
        return self._active_turn

    def _add_note(self, text: str, *, style: str = "muted") -> None:
        self.viewport_stack.setCurrentIndex(1)
        color = {"ok": OK_HEX, "warn": WARN_HEX, "err": ERR_HEX, "muted": TEXT_3}.get(
            style, ACCENT if style.startswith("#") else TEXT_2
        )
        lbl = QLabel(text)
        lbl.setWordWrap(True)
        lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        lbl.setStyleSheet(f"color: {color}; font-family: {MONO_STACK}; font-size: 12px; padding: 2px 0px;")
        self.chat_lay.insertWidget(self.chat_lay.count() - 1, lbl)
        self._scroll_bottom()

    def _copy_to_clipboard(self, text: str) -> None:
        QApplication.clipboard().setText(text)
        self.ticker_lbl.setText("Copied reply to clipboard")
        self.ticker_lbl.setVisible(True)
        QTimer.singleShot(1600, lambda: self.ticker_lbl.setVisible(False) if not self._running else None)

    def _handle_event(self, ev: dict[str, Any]) -> None:
        etype = str(ev.get("type") or "")
        if etype == "state":
            self._apply_state(ev)
        elif etype == "user_message":
            txt = str(ev.get("text") or "")
            self.title_lbl.setText(" ".join(txt.split())[:48] or "Chat")
            self._add_user_card(txt)
        elif etype == "turn_started":
            self._set_running(True)
            self._ensure_assistant_turn()
        elif etype in ("turn_done", "turn_cancelled"):
            self._set_running(False)
            self._active_turn = None
            self.ticker_lbl.setVisible(False)
        elif etype == "status":
            t = str(ev.get("text") or "").strip()
            self.ticker_lbl.setText(t)
            self.ticker_lbl.setVisible(bool(t))
        elif etype == "reasoning_delta":
            self._ensure_assistant_turn().add_reasoning(str(ev.get("text") or ""), show_expanded=self._show_thinking)
            self._scroll_bottom()
        elif etype == "content_delta":
            self._ensure_assistant_turn().add_content(str(ev.get("text") or ""))
            self._scroll_bottom()
        elif etype == "tool_delta":
            self._ensure_assistant_turn().add_tool_delta(ev)
            self._scroll_bottom()
        elif etype == "tool_result":
            self._ensure_assistant_turn().add_tool_result(ev)
            self._scroll_bottom()
        elif etype == "assistant_meta":
            self._ensure_assistant_turn().set_meta(str(ev.get("text") or ""))
            self._scroll_bottom()
        elif etype == "note":
            self._add_note(str(ev.get("text") or ""), style=str(ev.get("style") or "muted"))
        elif etype == "approval_request":
            self._pending_approval_id = str(ev.get("request_id") or "")
            self.approval_title.setText(f"Permission: {ev.get('headline') or ev.get('tool_name')}")
            self.approval_body.setPlainText(str(ev.get("body") or "(no preview)"))
            self.approval_card.setVisible(True)
        elif etype == "chat_loaded":
            msgs = ev.get("messages") or []
            self._clear_chat_widgets()
            if not msgs:
                self.title_lbl.setText("New chat")
                self.viewport_stack.setCurrentIndex(0)
            else:
                self.viewport_stack.setCurrentIndex(1)
                for m in msgs:
                    role = m.get("role")
                    content = str(m.get("content") or "")
                    if not content.strip():
                        continue
                    if role == "user":
                        self._add_user_card(content)
                    elif role == "assistant":
                        turn = AssistantTurnBlock()
                        turn.copy_requested.connect(self._copy_to_clipboard)
                        turn.add_content(content)
                        turn._md_block.flush() if turn._md_block is not None else None
                        self.chat_lay.insertWidget(self.chat_lay.count() - 1, turn)
                self._active_turn = None
                first_u = next((str(m.get("content") or "") for m in msgs if m.get("role") == "user"), "Chat")
                self.title_lbl.setText(" ".join(first_u.split())[:48] or "Chat")
                self._scroll_bottom()

    def _set_running(self, running: bool) -> None:
        self._running = running
        self.send_btn.setText("Stop" if running else "Send")
        self.send_btn.setObjectName("stop_btn" if running else "send_btn")
        self.send_btn.style().unpolish(self.send_btn)
        self.send_btn.style().polish(self.send_btn)

    def _update_ram_label(self, state: dict[str, Any] | None = None) -> None:
        gui_mb = _read_self_rss_mb()
        tot_mb = round(gui_mb + self._backend_rss_mb, 1)
        eng_gb = float((state or {}).get("rss_gb") or 0.0) if state else getattr(self, "_last_eng_gb", 0.0)
        self._last_eng_gb = eng_gb
        spd = (state or {}).get("decode_tok_s") if state else getattr(self, "_last_spd", None)
        self._last_spd = spd
        ctx_pct = int((state or {}).get("ctx_pct") or 0) if state else getattr(self, "_last_ctx", 0)
        self._last_ctx = ctx_pct
        bits = [f"{eng_gb:.1f}G", f"{tot_mb:.0f} MB"]
        if spd:
            bits.append(f"{spd:.1f} t/s")
        if ctx_pct:
            bits.append(f"{ctx_pct}%")
        self.tel_stats_lbl.setText(" · ".join(bits))
        self.ram_bar.setValue(max(0, min(125, int(eng_gb * 10))))

    def _render_conv_list(self) -> None:
        q = self.chat_filter.text().strip().lower()
        self.conv_list.blockSignals(True)
        self.conv_list.clear()
        for c in self._all_convs:
            title = str(c.get("title") or "Chat")
            if q and q not in title.lower():
                continue
            it = QListWidgetItem(title)
            it.setToolTip(str(c.get("updated_at") or ""))
            it.setData(Qt.ItemDataRole.UserRole, c.get("session_id"))
            self.conv_list.addItem(it)
            if c.get("session_id") == self._active_sid:
                self.conv_list.setCurrentItem(it)
        self.conv_list.blockSignals(False)

    def _apply_state(self, st: dict[str, Any]) -> None:
        self._online = bool(st.get("online"))
        busy = bool(st.get("engine_busy"))
        self._backend_rss_mb = float(st.get("backend_rss_mb") or 0.0)
        self._show_thinking = bool(st.get("show_thinking", True))
        self._sandbox_mode = str(st.get("sandbox_mode") or "off")
        self._undo_count = int(st.get("undo_count") or 0)
        self._gates_count = len(st.get("gates") or [])
        self._active_sid = str(st.get("session_id") or "")
        self._set_running(bool(st.get("running")))

        if busy:
            self.status_lbl.setText("Starting")
            self.status_lbl.setStyleSheet(f"color: {WARN_HEX}; font-size: 11px;")
            self.engine_btn.setEnabled(False)
        elif self._online:
            self.status_lbl.setText("Online")
            self.status_lbl.setStyleSheet(f"color: {OK_HEX}; font-size: 11px;")
            self.engine_btn.setText("Stop")
            self.engine_btn.setEnabled(True)
        else:
            self.status_lbl.setText("Offline")
            self.status_lbl.setStyleSheet(f"color: {TEXT_3}; font-size: 11px;")
            self.engine_btn.setText("Start")
            self.engine_btn.setEnabled(True)

        self.model_lbl.setText(str(st.get("model_id") or "baymax_v1_35b"))
        ws = st.get("workspace") or {}
        self._active_ws_mode = str(ws.get("mode") or "system")
        self._active_ws_path = str(ws.get("path") or "")
        self.ws_badge.setText(str(ws.get("label") or "system"))
        self.ws_badge.setToolTip(self._active_ws_path)

        self.ws_all_btn.setProperty("active", self._active_ws_mode == "system")
        self.ws_all_btn.style().unpolish(self.ws_all_btn)
        self.ws_all_btn.style().polish(self.ws_all_btn)

        # Update Projects list
        projects = st.get("projects") or []
        self.proj_list.blockSignals(True)
        self.proj_list.clear()
        for p in projects:
            name = str(p.get("name") or "")
            pmode = str(p.get("mode") or "project")
            ppath = str(p.get("path") or "")
            tag = "scratch" if pmode == "scratch" else "project"
            it = QListWidgetItem(f"{name}  ({tag})")
            it.setData(Qt.ItemDataRole.UserRole, ppath)
            it.setToolTip(ppath)
            self.proj_list.addItem(it)
            if ppath and ppath == self._active_ws_path:
                self.proj_list.setCurrentItem(it)
        self.proj_list.blockSignals(False)
        self.proj_empty_lbl.setVisible(len(projects) == 0)
        self.proj_list.setVisible(len(projects) > 0)

        self._update_ram_label(st)

        self._syncing_combos = True
        try:
            for combo, key in ((self.think_combo, "thinking"), (self.mode_combo, "mode")):
                val = str(st.get(key) or "")
                idx = combo.findData(val)
                if idx >= 0 and combo.currentIndex() != idx:
                    combo.setCurrentIndex(idx)
        finally:
            self._syncing_combos = False

        self._all_convs = list(st.get("conversations") or [])
        self._render_conv_list()

    # --- Slash palette & composer actions ---

    def _on_composer_focus(self, focused: bool) -> None:
        self.comp_box.setProperty("focused", focused)
        self.comp_box.style().unpolish(self.comp_box)
        self.comp_box.style().polish(self.comp_box)

    def _on_composer_changed(self) -> None:
        is_open = self.slash_popup.update_filter(self.composer.toPlainText())
        self.composer.set_slash_open(is_open)

    def _toggle_slash_hint(self) -> None:
        cur = self.composer.toPlainText()
        if cur.startswith("/"):
            self.composer.clear()
        else:
            self.composer.setPlainText("/")
            self.composer.setFocus()
            c = self.composer.textCursor()
            c.movePosition(c.MoveOperation.End)
            self.composer.setTextCursor(c)

    def _on_slash_tab(self) -> None:
        cmd = self.slash_popup.current_command()
        if not cmd:
            return
        self.composer.setPlainText(cmd + " ")
        c = self.composer.textCursor()
        c.movePosition(c.MoveOperation.End)
        self.composer.setTextCursor(c)
        self.slash_popup.setVisible(False)
        self.composer.set_slash_open(False)

    def _on_slash_chosen(self, cmd: str, run_now: bool) -> None:
        if run_now:
            self.composer.clear()
            self.slash_popup.setVisible(False)
            self.composer.set_slash_open(False)
            self._submit_text(cmd)
        else:
            self.composer.setPlainText(cmd + " ")
            self.composer.setFocus()
            c = self.composer.textCursor()
            c.movePosition(c.MoveOperation.End)
            self.composer.setTextCursor(c)
            self.slash_popup.setVisible(False)
            self.composer.set_slash_open(False)

    def _on_escape(self) -> None:
        if self.slash_popup.isVisible():
            self.slash_popup.setVisible(False)
            self.composer.set_slash_open(False)
            return
        self._on_stop()

    def _submit_text(self, text: str) -> None:
        clean = text.strip()
        if not clean:
            return
        self._send_cmd({"cmd": "send", "text": clean})

    def _on_send_or_stop(self) -> None:
        if self._running:
            self._on_stop()
            return
        if self.slash_popup.isVisible():
            cur = self.composer.toPlainText().strip()
            pick = self.slash_popup.current_command()
            if pick and cur != pick and not any(c[0] == cur for c in SLASH_COMMANDS):
                needs_arg = pick in ("/project", "/cwd", "/btw", "/tdd", "/build", "/kb", "/map", "/screen", "/mode", "/thinking", "/sandbox", "/temp", "/plan", "/profile")
                self._on_slash_chosen(pick, not needs_arg)
                return
        txt = self.composer.toPlainText().strip()
        if not txt:
            return
        self.composer.clear()
        self.slash_popup.setVisible(False)
        self.composer.set_slash_open(False)
        self._submit_text(txt)

    def _on_stop(self) -> None:
        if self._running:
            self._send_cmd({"cmd": "stop"})

    def _resolve_approval(self, choice: str) -> None:
        rid = self._pending_approval_id
        self.approval_card.setVisible(False)
        self._pending_approval_id = None
        if rid:
            self._send_cmd({"cmd": "approval", "request_id": rid, "choice": choice})

    def _on_think_changed(self) -> None:
        if not self._syncing_combos:
            self._send_cmd({"cmd": "set_thinking", "value": self.think_combo.currentData()})

    def _on_mode_changed(self) -> None:
        if not self._syncing_combos:
            self._send_cmd({"cmd": "set_mode", "value": self.mode_combo.currentData()})

    def _on_engine_toggle(self) -> None:
        self._send_cmd({"cmd": "engine_stop" if self._online else "engine_start"})

    def _on_actions_menu(self) -> None:
        menu = QMenu(self)
        undo_lbl = f"Undo last edit ({getattr(self, '_undo_count', 0)})" if getattr(self, "_undo_count", 0) else "Undo last edit"
        a_undo = menu.addAction(undo_lbl)
        a_gf = menu.addAction("Goldfish blind review")
        a_tv = menu.addAction("Hide reasoning" if self._show_thinking else "Show reasoning")
        menu.addSeparator()

        gates_menu = menu.addMenu(f"Gates ({getattr(self, '_gates_count', 0)})")
        a_grun = gates_menu.addAction("Run locked gates")
        a_gadd = gates_menu.addAction("Add gate command…")
        a_gclr = gates_menu.addAction("Clear gates")

        sb_menu = menu.addMenu(f"Sandbox ({getattr(self, '_sandbox_mode', 'off')})")
        a_sb_off = sb_menu.addAction("Off")
        a_sb_ws = sb_menu.addAction("Workspace")
        a_sb_st = sb_menu.addAction("Strict")

        menu.addSeparator()
        a_idx = menu.addAction("Index workspace into kb.db")
        a_map = menu.addAction("Show AST symbol map")
        a_cmd = menu.addAction("Slash commands (/)")
        menu.addSeparator()
        a_rst = menu.addAction("Reset brain…")

        chosen = menu.exec(self.cursor().pos())
        if chosen == a_undo:
            self._send_cmd({"cmd": "undo"})
        elif chosen == a_gf:
            self._send_cmd({"cmd": "goldfish"})
        elif chosen == a_tv:
            self._send_cmd({"cmd": "toggle_think_view"})
        elif chosen == a_grun:
            self._send_cmd({"cmd": "gates_run"})
        elif chosen == a_gadd:
            cmd, ok = QInputDialog.getText(self, "Add gate", "Verification command (must exit 0):")
            if ok and cmd.strip():
                self._send_cmd({"cmd": "gates_add", "command": cmd.strip()})
        elif chosen == a_gclr:
            self._send_cmd({"cmd": "gates_clear"})
        elif chosen == a_sb_off:
            self._send_cmd({"cmd": "set_sandbox", "value": "off"})
        elif chosen == a_sb_ws:
            self._send_cmd({"cmd": "set_sandbox", "value": "workspace"})
        elif chosen == a_sb_st:
            self._send_cmd({"cmd": "set_sandbox", "value": "strict"})
        elif chosen == a_idx:
            self._send_cmd({"cmd": "index_workspace"})
        elif chosen == a_map:
            self._send_cmd({"cmd": "map_workspace"})
        elif chosen == a_cmd:
            self._toggle_slash_hint()
        elif chosen == a_rst:
            self._on_reset_brain()

    def _pick_project(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Open project folder", str(Path.home()))
        if folder:
            self._send_cmd({"cmd": "switch_workspace", "kind": "project", "path": folder})

    def _on_proj_clicked(self, item: QListWidgetItem) -> None:
        ppath = item.data(Qt.ItemDataRole.UserRole)
        if ppath:
            self._send_cmd({"cmd": "switch_workspace", "kind": "project", "path": str(ppath)})

    def _on_proj_menu(self, pos: Any) -> None:
        item = self.proj_list.itemAt(pos)
        if item is None:
            return
        ppath = str(item.data(Qt.ItemDataRole.UserRole) or "")
        if not ppath:
            return
        menu = QMenu(self)
        a_open = menu.addAction("Switch to project")
        a_idx = menu.addAction("Index into kb.db")
        a_map = menu.addAction("Show AST map")
        a_fm = menu.addAction("Open folder")
        chosen = menu.exec(self.proj_list.mapToGlobal(pos))
        if chosen == a_open:
            self._send_cmd({"cmd": "switch_workspace", "kind": "project", "path": ppath})
        elif chosen == a_idx:
            self._send_cmd({"cmd": "index_workspace", "path": ppath})
        elif chosen == a_map:
            self._send_cmd({"cmd": "switch_workspace", "kind": "project", "path": ppath})
            self._send_cmd({"cmd": "map_workspace"})
        elif chosen == a_fm:
            subprocess.Popen(["xdg-open", ppath], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def _on_conv_clicked(self, item: QListWidgetItem) -> None:
        sid = item.data(Qt.ItemDataRole.UserRole)
        if sid:
            self._send_cmd({"cmd": "load_chat", "session_id": str(sid)})

    def _on_conv_menu(self, pos: Any) -> None:
        item = self.conv_list.itemAt(pos)
        if item is None:
            return
        sid = item.data(Qt.ItemDataRole.UserRole)
        menu = QMenu(self)
        act_del = menu.addAction("Delete chat")
        if menu.exec(self.conv_list.mapToGlobal(pos)) == act_del and sid:
            self._send_cmd({"cmd": "delete_chat", "session_id": str(sid)})

    def _on_reset_brain(self) -> None:
        ans = QMessageBox.question(
            self,
            "Reset brain",
            "Erase all chats, saved facts, learned lessons, gate logs, and KB cache?\nModel weights and hardware calibration stay untouched.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if ans == QMessageBox.StandardButton.Yes:
            self._send_cmd({"cmd": "reset_brain"})

    def closeEvent(self, event: Any) -> None:
        self._poll_timer.stop()
        if self.proc.state() == QProcess.ProcessState.Running:
            self._send_cmd({"cmd": "shutdown"})
            if not self.proc.waitForFinished(4000):
                self.proc.terminate()
                self.proc.waitForFinished(1500)
        super().closeEvent(event)


def _apply_dark_palette(app: QApplication) -> None:
    pal = QPalette()
    pal.setColor(QPalette.ColorRole.Window, QColor(BG))
    pal.setColor(QPalette.ColorRole.WindowText, QColor(TEXT_1))
    pal.setColor(QPalette.ColorRole.Base, QColor(SURFACE))
    pal.setColor(QPalette.ColorRole.AlternateBase, QColor(SURFACE_HI))
    pal.setColor(QPalette.ColorRole.Text, QColor(TEXT_1))
    pal.setColor(QPalette.ColorRole.Button, QColor(SURFACE))
    pal.setColor(QPalette.ColorRole.ButtonText, QColor(TEXT_1))
    pal.setColor(QPalette.ColorRole.Highlight, QColor(SURFACE_HI))
    pal.setColor(QPalette.ColorRole.HighlightedText, QColor(ACCENT))
    app.setPalette(pal)
    app.setStyleSheet(STYLESHEET)


def build_gui_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="baymax-gui")
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument("--api-key", default="local")
    p.add_argument("--model", default=None)
    p.add_argument("--cwd", default=".")
    p.add_argument("--project", default=None)
    p.add_argument("--scratch", action="store_true")
    p.add_argument("--all-chat", action="store_true")
    p.add_argument("--thinking", default="auto")
    p.add_argument("--mode", default="auto-read")
    p.add_argument("--profile", default="baymax")
    p.add_argument("--no-auto-start", action="store_true")
    p.add_argument("--keep-daemon", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_gui_parser().parse_args(argv)
    repo_root = Path(__file__).resolve().parents[2]
    os.environ.setdefault("QT_ENABLE_HIGHDPI_SCALING", "1")
    qt_app = QApplication(sys.argv[:1])
    qt_app.setApplicationName("Baymax")
    font = QFont("Inter", 10)
    font.setStyleHint(QFont.StyleHint.SansSerif)
    qt_app.setFont(font)
    _apply_dark_palette(qt_app)

    win = BaymaxMainWindow(args, repo_root)
    win.show()
    return int(qt_app.exec())


if __name__ == "__main__":
    raise SystemExit(main())
