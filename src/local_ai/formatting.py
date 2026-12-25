"""Markdown normalization and zero-lag incremental terminal renderer for Baymax ♥."""

from __future__ import annotations

import re
from typing import Any, Callable

# Matches standalone bold header lines such as "**Overview**", "**1. Setup:**", "**Fix Summary**:"
_STANDALONE_BOLD_HEADING_RE = re.compile(
    r"^\s*\*\*(?P<title>[^*\n]{2,88}?)\*\*\s*(?P<trailing>:?)\s*$"
)
_ATX_HEADING_RE = re.compile(r"^\s*(#{1,6})\s+(.+?)\s*#*\s*$")
_FENCE_OPEN_RE = re.compile(r"^\s*(```|~~~)\s*([A-Za-z0-9_+.\-#]*)\s*$")
_FENCE_CLOSE_RE = re.compile(r"^\s*(```|~~~)\s*$")
_HRULE_RE = re.compile(r"^\s*([-*_])\1{2,}\s*$")
_BULLET_RE = re.compile(r"^(\s*)[-*+]\s+(.*)$")
_ORDERED_RE = re.compile(r"^(\s*)(\d+)\.\s+(.*)$")
_QUOTE_RE = re.compile(r"^\s*>\s?(.*)$")

# Inline spans: code backticks, bold (**...** or __...__), italic (*...*)
_INLINE_SPAN_RE = re.compile(
    r"(`[^`\n]+`|\*\*[^*\n]+?\*\*|\*[^*\n]+?\*)"
)

_ANSI_RESET = "\033[0m"
_ANSI_BOLD_ACCENT = "\033[1;38;2;255;199;153m"
_ANSI_H1 = "\033[1;4;38;2;255;199;153m"
_ANSI_H2 = "\033[1;38;2;255;199;153m"
_ANSI_H3 = "\033[1;38;2;255;219;184m"
_ANSI_MUTED = "\033[38;2;140;140;152m"
_ANSI_BORDER = "\033[38;2;92;82;74m"
_ANSI_CODE_INLINE = "\033[38;2;255;199;153;48;2;24;24;32m"
_ANSI_BOLD = "\033[1;38;2;245;247;250m"
_ANSI_ITALIC = "\033[3;38;2;220;214;208m"
_ANSI_TEXT = "\033[38;2;230;237;243m"


def promote_bold_heading(line: str) -> str:
    """Convert standalone `**Section Title**` lines into real `## Section Title` headings."""
    m = _STANDALONE_BOLD_HEADING_RE.match(line)
    if not m:
        return line
    title = m.group("title").strip().rstrip(":").strip()
    if not title:
        return line
    # Avoid promoting normal bolded sentences that end with periods/questions.
    if title.endswith((".", "?", "!")):
        return line
    return f"## {title}"


def normalize_markdown_reply(text: str) -> str:
    """Normalize standalone bold headers into `##` headings and close unclosed code fences."""
    if not text:
        return ""
    lines = text.splitlines()
    out: list[str] = []
    in_fence = False
    fence_char = "```"
    for line in lines:
        if not in_fence:
            m_open = _FENCE_OPEN_RE.match(line)
            if m_open:
                in_fence = True
                fence_char = m_open.group(1)
                out.append(line)
                continue
            out.append(promote_bold_heading(line))
        else:
            m_close = _FENCE_CLOSE_RE.match(line)
            if m_close and m_close.group(1) == fence_char:
                in_fence = False
            out.append(line)
    if in_fence:
        out.append(fence_char)
    joined = "\n".join(out)
    if text.endswith("\n"):
        joined += "\n"
    return joined


def _render_inline_ansi(text: str, base_style: str = _ANSI_TEXT) -> str:
    """Render inline `` `code` ``, `**bold**`, and `*italic*` to fast 24-bit ANSI sequences."""
    parts: list[str] = []
    pos = 0
    for m in _INLINE_SPAN_RE.finditer(text):
        if m.start() > pos:
            parts.append(f"{base_style}{text[pos:m.start()]}")
        tok = m.group(0)
        if tok.startswith("`") and tok.endswith("`") and len(tok) >= 2:
            parts.append(f"{_ANSI_CODE_INLINE} {tok[1:-1]} {_ANSI_RESET}")
        elif tok.startswith("**") and tok.endswith("**") and len(tok) >= 4:
            parts.append(f"{_ANSI_BOLD}{tok[2:-2]}{_ANSI_RESET}")
        elif tok.startswith("*") and tok.endswith("*") and len(tok) >= 2:
            parts.append(f"{_ANSI_ITALIC}{tok[1:-1]}{_ANSI_RESET}")
        else:
            parts.append(f"{base_style}{tok}")
        pos = m.end()
    if pos < len(text):
        parts.append(f"{base_style}{text[pos:]}")
    return "".join(parts) + _ANSI_RESET


def _build_pygments_highlighter(lang: str) -> Callable[[str], str]:
    """Return a single-line ANSI highlighter for `lang` with graceful plaintext fallback."""
    clean = (lang or "").strip().lower()
    if not clean:
        return lambda code_line: f"{_ANSI_TEXT}{code_line}{_ANSI_RESET}"
    try:
        from pygments import highlight
        from pygments.formatters import TerminalTrueColorFormatter
        from pygments.lexers import get_lexer_by_name
        from pygments.util import ClassNotFound

        try:
            lexer = get_lexer_by_name(clean)
        except ClassNotFound:
            return lambda code_line: f"{_ANSI_TEXT}{code_line}{_ANSI_RESET}"
        formatter = TerminalTrueColorFormatter(style="monokai")

        def _hl(code_line: str) -> str:
            if not code_line:
                return ""
            rendered = highlight(code_line, lexer, formatter).rstrip("\r\n")
            return f"{rendered}{_ANSI_RESET}"

        return _hl
    except Exception:
        return lambda code_line: f"{_ANSI_TEXT}{code_line}{_ANSI_RESET}"


class TerminalMarkdownStream:
    """Line-and-fence incremental Markdown renderer with zero redraw overhead.

    Streams headings, inline emphasis, lists, and syntax-highlighted fenced code blocks
    cleanly line-by-line while preserving Konsole native scrollback.
    """

    def __init__(self, write_fn: Callable[[str], Any], *, is_tty: bool = True, width: int = 84) -> None:
        self._write = write_fn
        self._is_tty = is_tty
        self._width = max(48, min(100, width))
        self._buf = ""
        self._in_fence = False
        self._fence_marker = "```"
        self._fence_lang = ""
        self._hl: Callable[[str], str] = lambda s: s
        self._blank_run = 0
        self._line_live = False
        self._line_style = _ANSI_TEXT

    def feed(self, chunk: str) -> None:
        """Accept raw token text and stream output token-by-token with zero whole-line stalls."""
        if not chunk:
            return
        self._buf += chunk
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            if self._line_live:
                self._finish_live_line(line)
            else:
                self._emit_line(line)
        if self._buf:
            self._try_stream_partial()

    def finish(self) -> None:
        """Flush trailing buffered characters and close any dangling fenced block."""
        if self._buf:
            if self._line_live:
                self._finish_live_line(self._buf)
            else:
                self._emit_line(self._buf)
            self._buf = ""
        if self._in_fence:
            self._emit_fence_close()
            self._in_fence = False

    def _finish_live_line(self, tail: str) -> None:
        """Complete a mid-stream line cleanly when `\\n` or EOF arrives."""
        clean = tail.rstrip("\r")
        if not self._is_tty:
            if clean:
                self._write(clean)
            self._write("\n")
            self._line_live = False
            self._line_style = _ANSI_TEXT
            return
        if self._in_fence:
            if clean:
                self._write(self._hl(clean) if self._hl else f"{_ANSI_TEXT}{clean}{_ANSI_RESET}")
            self._write(f"{_ANSI_RESET}\n")
        else:
            if clean:
                self._write(_render_inline_ansi(clean, self._line_style))
            self._write(f"{_ANSI_RESET}\n")
        self._line_live = False
        self._line_style = _ANSI_TEXT

    def _safe_inline_cut(self, text: str) -> int:
        """Hold only incomplete trailing inline `*` / `` ` `` markup (bounded to <=48 chars)."""
        if not text:
            return 0
        last_open = -1
        # Check unmatched backtick or star within the last 48 chars so unclosed markers never stall.
        tail = text[-48:]
        base = len(text) - len(tail)
        if tail.count("`") % 2 == 1:
            last_open = max(last_open, base + tail.rfind("`"))
        elif tail.count("*") % 2 == 1:
            idx = tail.rfind("*")
            # Include preceding `*` if it opened a `**` pair.
            if idx > 0 and tail[idx - 1] == "*":
                idx -= 1
            last_open = max(last_open, base + idx)
        elif text.endswith("\\"):
            last_open = len(text) - 1
        return last_open if last_open >= 0 else len(text)

    def _write_live_inline(self, text: str) -> None:
        if not text:
            return
        if self._is_tty:
            self._write(_render_inline_ansi(text, self._line_style))
        else:
            self._write(text)

    def _try_stream_partial(self) -> None:
        """Emit unambiguous tokens immediately mid-line instead of waiting for `\\n`."""
        if self._in_fence:
            if not self._line_live:
                s = self._buf.lstrip(" \t")
                # Wait only while line start could still match ``` or ~~~ closing fence.
                if len(s) <= 4 and (
                    not s or "```".startswith(s) or "~~~".startswith(s) or s.startswith(("```", "~~~"))
                ):
                    return
                self._blank_run = 0
                if self._is_tty:
                    self._write(f"  {_ANSI_BORDER}│{_ANSI_RESET} ")
                self._line_live = True
            if self._buf:
                if self._is_tty:
                    self._write(f"{_ANSI_TEXT}{self._buf}{_ANSI_RESET}")
                else:
                    self._write(self._buf)
                self._buf = ""
            return

        if not self._line_live:
            raw = self._buf
            stripped = raw.lstrip(" ")
            # Wait briefly only on whitespace or potentially ambiguous line prefixes.
            if not stripped:
                return
            if (
                "```".startswith(stripped)
                or "~~~".startswith(stripped)
                or stripped.startswith(("```", "~~~"))
            ):
                return
            if stripped.startswith("**") and "**" not in stripped[2:] and len(stripped) <= 92:
                return
            if len(stripped) <= 5 and set(stripped) <= {"-", "*", "_"}:
                return
            if stripped in ("-", "*", "+", ">"):
                return
            if len(stripped) <= 4 and (stripped.isdigit() or (stripped[:-1].isdigit() and stripped[-1] == ".")):
                return
            if stripped.startswith("#"):
                m_head = re.match(r"^\s*(#{1,6})\s+(\S.*)$", raw)
                if not m_head:
                    if len(stripped) <= 8:
                        return
                else:
                    level = len(m_head.group(1))
                    if not self._is_tty:
                        self._write(f"{m_head.group(1)} ")
                    elif level == 1:
                        self._write(f"\n{_ANSI_H1}")
                        self._line_style = _ANSI_H1
                    elif level == 2:
                        self._write(f"\n{_ANSI_H2}▸ ")
                        self._line_style = _ANSI_H2
                    else:
                        self._write(f"{_ANSI_H3}")
                        self._line_style = _ANSI_H3
                    self._blank_run = 0
                    self._line_live = True
                    self._buf = m_head.group(2)
                    cut_h = self._safe_inline_cut(self._buf)
                    if cut_h > 0:
                        part_h = self._buf[:cut_h]
                        self._buf = self._buf[cut_h:]
                        self._write_live_inline(part_h)
                    return

            if not raw.strip():
                return

            m_quote = _QUOTE_RE.match(raw)
            m_bul = _BULLET_RE.match(raw)
            m_ord = _ORDERED_RE.match(raw)
            self._blank_run = 0
            if m_quote:
                if self._is_tty:
                    self._write(f"  {_ANSI_BOLD_ACCENT}│{_ANSI_RESET} ")
                    self._line_style = _ANSI_ITALIC
                    self._buf = m_quote.group(1)
            elif m_bul:
                indent, body = m_bul.groups()
                if self._is_tty:
                    self._write(f"  {indent}{_ANSI_BOLD_ACCENT}•{_ANSI_RESET} ")
                    self._line_style = _ANSI_TEXT
                    self._buf = body
            elif m_ord:
                indent, num, body = m_ord.groups()
                if self._is_tty:
                    self._write(f"  {indent}{_ANSI_BOLD_ACCENT}{num}.{_ANSI_RESET} ")
                    self._line_style = _ANSI_TEXT
                    self._buf = body
            else:
                if len(stripped) < 3:
                    return
                self._line_style = _ANSI_TEXT
            self._line_live = True

        cut = self._safe_inline_cut(self._buf)
        if cut > 0:
            emit_part = self._buf[:cut]
            self._buf = self._buf[cut:]
            self._write_live_inline(emit_part)

    def _emit_line(self, raw_line: str) -> None:
        line = raw_line.rstrip("\r")
        if not self._in_fence:
            m_open = _FENCE_OPEN_RE.match(line)
            if m_open:
                self._blank_run = 0
                self._in_fence = True
                self._fence_marker = m_open.group(1)
                self._fence_lang = m_open.group(2).strip()
                self._hl = _build_pygments_highlighter(self._fence_lang) if self._is_tty else (lambda s: s)
                self._emit_fence_open(self._fence_lang)
                return

            normalized = promote_bold_heading(line)
            if not normalized.strip():
                self._blank_run += 1
                if self._blank_run <= 1:
                    self._write("\n")
                return
            self._blank_run = 0

            if not self._is_tty:
                self._write(f"{normalized}\n")
                return

            self._write(self._format_prose_line(normalized) + "\n")
            return

        m_close = _FENCE_CLOSE_RE.match(line)
        if m_close and m_close.group(1) == self._fence_marker:
            self._in_fence = False
            self._emit_fence_close()
            return

        if not self._is_tty:
            self._write(f"{line}\n")
        else:
            self._write(f"  {_ANSI_BORDER}│{_ANSI_RESET} {self._hl(line)}\n")

    def _emit_fence_open(self, lang: str) -> None:
        if not self._is_tty:
            self._write(f"```{lang}\n")
            return
        label = lang or "code"
        bar_len = max(8, self._width - len(label) - 7)
        self._write(
            f"  {_ANSI_BORDER}┌─{_ANSI_RESET} {_ANSI_BOLD_ACCENT}{label}{_ANSI_RESET} "
            f"{_ANSI_BORDER}{'─' * bar_len}{_ANSI_RESET}\n"
        )

    def _emit_fence_close(self) -> None:
        if not self._is_tty:
            self._write(f"{self._fence_marker}\n")
            return
        bar_len = max(16, self._width - 3)
        self._write(f"  {_ANSI_BORDER}└{'─' * bar_len}{_ANSI_RESET}\n")

    def _format_prose_line(self, line: str) -> str:
        m_head = _ATX_HEADING_RE.match(line)
        if m_head:
            level = len(m_head.group(1))
            body = m_head.group(2).strip()
            if level == 1:
                return f"\n{_ANSI_H1}{body}{_ANSI_RESET}"
            if level == 2:
                return f"\n{_ANSI_H2}▸ {body}{_ANSI_RESET}"
            return f"{_ANSI_H3}{body}{_ANSI_RESET}"

        if _HRULE_RE.match(line):
            return f"  {_ANSI_MUTED}{'─' * (self._width - 4)}{_ANSI_RESET}"

        m_quote = _QUOTE_RE.match(line)
        if m_quote:
            return f"  {_ANSI_BOLD_ACCENT}│{_ANSI_RESET} {_render_inline_ansi(m_quote.group(1), _ANSI_ITALIC)}"

        m_bul = _BULLET_RE.match(line)
        if m_bul:
            indent, body = m_bul.groups()
            pad = "  " + indent
            return f"{pad}{_ANSI_BOLD_ACCENT}•{_ANSI_RESET} {_render_inline_ansi(body)}"

        m_ord = _ORDERED_RE.match(line)
        if m_ord:
            indent, num, body = m_ord.groups()
            pad = "  " + indent
            return f"{pad}{_ANSI_BOLD_ACCENT}{num}.{_ANSI_RESET} {_render_inline_ansi(body)}"

        return _render_inline_ansi(line)
