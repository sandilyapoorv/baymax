"""Deterministic ACI preflight command verifier and structured error receipts (<1 ms).

Keeps local tool execution grounded on Fedora 45 without spending model turns on
known dead-end commands (`docker`, `pip3`, `bun`, `dnf install gradle`, GUI `--version`)
or flooding the context window with raw failing build logs.
"""

from __future__ import annotations

import re
import shlex
import shutil
from pathlib import Path
from typing import Any, Callable

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_EXIT_CODE_RE = re.compile(r"^exit_code:\s*(-?\d+)", re.MULTILINE)
_VERSION_FLAGS = frozenset({"--version", "-v", "-V", "version"})
_DNF_MUTATING_SUBCMDS = frozenset(
    {"install", "reinstall", "upgrade", "update", "remove", "erase", "groupinstall", "autoremove", "downgrade"}
)
_GUI_APPS = frozenset(
    {
        "brave",
        "brave-browser",
        "firefox",
        "code",
        "telegram-desktop",
        "konsole",
        "dolphin",
        "nautilus",
        "gimp",
        "libreoffice",
        "vlc",
        "discord",
        "spotify",
        "google-chrome",
        "chromium",
        "chromium-browser",
        "obsidian",
    }
)
_MISSING_TOOL_HINTS: dict[str, tuple[str, str]] = {
    "cmake": (
        "missing_cmake",
        "Use `gcc`/`make` if sufficient, or install a user-space CMake tarball under `~/.local/opt/cmake`.",
    ),
    "rustc": (
        "missing_rustc",
        "Rust toolchain is not installed globally. Install locally with rustup (`CARGO_HOME=~/.local/share/cargo`) only if Rust is required.",
    ),
    "go": (
        "missing_go",
        "Go is not installed globally. Extract a Go tarball into `~/.local/opt/go` and symlink `~/.local/bin/go` if required.",
    ),
}

# Location extractors across Python, Kotlin/Java/Gradle, TS/JS, C/C++, Rust, and Go.
_PY_LOC_RE = re.compile(r'File\s+"([^"]+)",\s+line\s+(\d+)')
_KOTLIN_LOC_RE = re.compile(r"(?:file://)?(/[A-Za-z0-9_./\-]+\.(?:kt|kts|java|gradle)):(\d+)(?::\d+)?")
_GENERIC_LOC_RE = re.compile(
    r"(?<![A-Za-z0-9_:/])((?:[A-Za-z0-9_.\-]+/)*[A-Za-z0-9_.\-]+\.(?:py|kt|kts|java|gradle|js|jsx|ts|tsx|c|h|cpp|hpp|rs|go|sh|json)):(\d+)(?::\d+)?"
)
_HEADLINE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?:ModuleNotFoundError|ImportError|SyntaxError|IndentationError|NameError|TypeError|AssertionError|ValueError|RuntimeError|FileNotFoundError):.+"),
    re.compile(r"^e:\s+.+"),
    re.compile(r"^FAILED\s+.+"),
    re.compile(r"^FAIL:\s+.+"),
    re.compile(r"^FAILURE:\s+.+"),
    re.compile(r"^BUILD FAILED.*"),
    re.compile(r"^Caused by:\s+.+"),
    re.compile(r"^.*:\s*command not found.*$", re.IGNORECASE),
    re.compile(r"^.*(?:Permission denied|Read-only file system|Operation not permitted).*$", re.IGNORECASE),
    re.compile(r"^.*(?:Unresolved reference|cannot find symbol|No match for argument|error\[E\d+\]|fatal error:|error:).+", re.IGNORECASE),
)


def _split_shell_segments(cmd: str) -> list[str]:
    """Split a shell command on `&&`, `||`, `;`, `|`, and newlines while honoring quotes."""
    segs: list[str] = []
    buf: list[str] = []
    quote: str | None = None
    i = 0
    n = len(cmd)
    while i < n:
        ch = cmd[i]
        if quote is not None:
            buf.append(ch)
            if ch == "\\" and quote == '"' and i + 1 < n:
                buf.append(cmd[i + 1])
                i += 2
                continue
            if ch == quote:
                quote = None
            i += 1
            continue
        if ch in ("'", '"'):
            quote = ch
            buf.append(ch)
            i += 1
            continue
        if ch == "\\" and i + 1 < n:
            buf.append(ch)
            buf.append(cmd[i + 1])
            i += 2
            continue
        if ch in (";", "\n"):
            seg = "".join(buf).strip()
            if seg:
                segs.append(seg)
            buf = []
            i += 1
            continue
        if ch in ("&", "|"):
            if i + 1 < n and cmd[i + 1] == ch:
                seg = "".join(buf).strip()
                if seg:
                    segs.append(seg)
                buf = []
                i += 2
                continue
            if ch == "|":
                seg = "".join(buf).strip()
                if seg:
                    segs.append(seg)
                buf = []
                i += 1
                continue
        buf.append(ch)
        i += 1
    tail = "".join(buf).strip()
    if tail:
        segs.append(tail)
    return segs


def _strip_prefixes(toks: list[str]) -> tuple[bool, list[str]]:
    """Strip leading env assignments and wrapper commands; return `(saw_sudo, remaining_tokens)`."""
    i = 0
    saw_sudo = False
    while i < len(toks):
        t = toks[i]
        if re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", t):
            i += 1
            continue
        base = Path(t).name
        if base == "sudo":
            saw_sudo = True
            i += 1
            while i < len(toks) and toks[i].startswith("-"):
                i += 1
            continue
        if base == "env":
            i += 1
            while i < len(toks) and ("=" in toks[i] or toks[i].startswith("-")):
                i += 1
            continue
        if base in ("timeout", "nice"):
            i += 1
            while i < len(toks) and toks[i].startswith("-"):
                if toks[i] in ("-n", "-s", "-k") and i + 1 < len(toks):
                    i += 2
                else:
                    i += 1
            if base == "timeout" and i < len(toks) and re.match(r"^\d+(?:\.\d+)?[smhd]?$", toks[i]):
                i += 1
            continue
        if base in ("exec", "command"):
            i += 1
            continue
        break
    return saw_sudo, toks[i:]


def _make_block(rule: str, seg: str, reason: str, suggestion: str) -> dict[str, str]:
    return {
        "rule": rule,
        "command": seg[:160],
        "reason": reason,
        "suggestion": suggestion,
        "message": f"[preflight:{rule}] {reason}\nSuggested: {suggestion}",
    }


def check_command_sanity(
    cmd: str,
    *,
    which_fn: Callable[[str], str | None] = shutil.which,
    allow_system_pkg: bool = False,
) -> dict[str, str] | None:
    """Fast (<1 ms) Fedora 45-aware preflight verifier for `run_command`."""
    raw = (cmd or "").strip()
    if not raw:
        return None
    for seg in _split_shell_segments(raw):
        try:
            toks = shlex.split(seg, posix=True)
        except ValueError:
            continue
        if not toks:
            continue
        saw_sudo, body = _strip_prefixes(toks)
        if not body:
            continue
        head = Path(body[0]).name
        rest = body[1:]

        # 1. GUI binary `--version` opens windows and hangs.
        if head in _GUI_APPS and len(rest) == 1 and rest[0] in _VERSION_FLAGS:
            return _make_block(
                "gui_version_probe",
                seg,
                f"Launching `{head} {rest[0]}` can open a GUI window instead of printing a version.",
                f"Use `rpm -q {head}` or `flatpak info <app_id>` instead.",
            )

        # 2. `docker` missing on Fedora 45 -> `podman`.
        if head == "docker" and which_fn("docker") is None and which_fn("podman") is not None:
            alt = shlex.join(["podman", *rest])
            return _make_block(
                "missing_docker",
                seg,
                "`docker` is not installed on this host (`podman` is installed).",
                f"Run `{alt}` instead.",
            )

        # 3. `pip3` missing globally -> `uv pip` or `python3 -m pip`.
        if head == "pip3" and which_fn("pip3") is None:
            if which_fn("uv") is not None:
                alt = shlex.join(["uv", "pip", *rest])
                sug = f"Run `{alt}` (or `python3 -m pip ...` inside a venv)."
            else:
                alt = shlex.join(["python3", "-m", "pip", *rest])
                sug = f"Run `{alt}` instead."
            return _make_block(
                "missing_pip3",
                seg,
                "`pip3` is not installed globally on this host.",
                sug,
            )

        # 4. `bun` missing -> `pnpm` or `npm`.
        if head == "bun" and which_fn("bun") is None:
            alt_bin = "pnpm" if which_fn("pnpm") is not None else "npm"
            alt = shlex.join([alt_bin, *rest]) if rest else alt_bin
            return _make_block(
                "missing_bun",
                seg,
                f"`bun` is not installed on this host (`{alt_bin}` is available).",
                f"Run `{alt}` instead.",
            )

        # 5. Mutating `dnf` / `sudo dnf` -> user-space install (especially `gradle`!).
        if head in ("dnf", "dnf5", "yum") and rest:
            sub_idx = 0
            while sub_idx < len(rest) and rest[sub_idx].startswith("-"):
                sub_idx += 1
            subcmd = rest[sub_idx].lower() if sub_idx < len(rest) else ""
            if subcmd in _DNF_MUTATING_SUBCMDS:
                pkgs = [p.lower() for p in rest[sub_idx + 1 :] if not p.startswith("-")]
                if "gradle" in pkgs:
                    return _make_block(
                        "dnf_gradle_userspace",
                        seg,
                        "`gradle` is not installed via `dnf` on Fedora 45 (and root isn't needed).",
                        "Download the Gradle zip into `~/.local/opt/gradle-<ver>` and symlink `~/.local/bin/gradle` (or use `./gradlew`).",
                    )
                if not allow_system_pkg:
                    prefix = "Privileged `sudo dnf`" if saw_sudo else "Unprivileged `dnf`"
                    return _make_block(
                        "privileged_dnf",
                        seg,
                        f"{prefix} {subcmd}` fails non-interactively without root permissions.",
                        "Prefer user-space installs (`uv`, `pnpm`, `flatpak --user`, or `~/.local/opt/<tool>` + `~/.local/bin/`). Only ask the user for `dnf` if a system library is strictly required.",
                    )

        # 6. `vercel` / `wrangler` -> `npx <tool>`.
        if head in ("vercel", "wrangler") and which_fn(head) is None and which_fn("npx") is not None:
            alt = shlex.join(["npx", head, *rest])
            return _make_block(
                f"missing_{head}",
                seg,
                f"`{head}` is not installed globally on this host.",
                f"Run `{alt}` instead.",
            )

        # 7. `clang` -> `gcc` when gcc exists; other missing native toolchains.
        if head == "clang" and which_fn("clang") is None and which_fn("gcc") is not None:
            alt = shlex.join(["gcc", *rest])
            return _make_block(
                "missing_clang",
                seg,
                "`clang` is not installed on this host (`gcc` is available).",
                f"Run `{alt}` instead.",
            )
        if head in _MISSING_TOOL_HINTS and which_fn(head) is None:
            rule, sug = _MISSING_TOOL_HINTS[head]
            return _make_block(rule, seg, f"`{head}` is not installed globally on this host.", sug)

    return None


def _strip_ansi(text: str) -> str:
    return _ANSI_RE.sub("", text or "")


def _extract_locations(text: str, *, max_items: int = 12) -> list[str]:
    candidates: list[tuple[str, str]] = []
    seen_pairs: set[str] = set()

    def _collect(file_path: str, line_no: str) -> None:
        fp = file_path.strip()
        ln = line_no.strip()
        key = f"{fp}:{ln}"
        if not fp or key in seen_pairs:
            return
        seen_pairs.add(key)
        candidates.append((fp, ln))

    for m in _PY_LOC_RE.finditer(text):
        _collect(m.group(1), m.group(2))
    for m in _KOTLIN_LOC_RE.finditer(text):
        _collect(m.group(1), m.group(2))
    for m in _GENERIC_LOC_RE.finditer(text):
        _collect(m.group(1), m.group(2))

    # First pass: one location per unique file path so multi-file failures aren't drowned by one file.
    found: list[str] = []
    seen_files: set[str] = set()
    used_keys: set[str] = set()
    for fp, ln in candidates:
        if fp in seen_files:
            continue
        seen_files.add(fp)
        key = f"{fp}:{ln}"
        used_keys.add(key)
        found.append(key)
        if len(found) >= max_items:
            return found
    for fp, ln in candidates:
        key = f"{fp}:{ln}"
        if key in used_keys:
            continue
        used_keys.add(key)
        found.append(key)
        if len(found) >= max_items:
            break
    return found


def _classify_error(text: str, exit_code: int | None) -> str:
    low = text.lower()
    if exit_code == 124 or "timed out" in low:
        return "timeout"
    if exit_code == 127 or "command not found" in low:
        return "command_not_found"
    if any(k in low for k in ("permission denied", "read-only file system", "operation not permitted")):
        return "permission_denied"
    if any(k in low for k in ("syntaxerror", "indentationerror", "unexpected token", "unclosed `", "unmatched `")):
        return "syntax_error"
    if any(k in low for k in ("modulenotfounderror", "importerror", "cannot find module")):
        return "import_error"
    if any(k in low for k in ("unresolved reference", "cannot find symbol", "nameerror", "referenceerror")):
        return "unresolved_ref"
    if any(k in low for k in ("no match for argument", "could not find", "unable to locate package", "package not found")):
        return "missing_package"
    if re.search(r"(?m)^(?:e:\s+|\[ksp\]|error\[E\d+\])", text) or any(
        k in low for k in ("compilation error", "compilation failed", "compiledebug", "compilerelease", "kspdebug", "aapt2", "fatal error:")
    ):
        return "build_failure"
    if (
        any(k in low for k in ("assertionerror", "=== failures ===", "tests failed", "test failed", "\nfail:", "failed tests/"))
        or bool(re.search(r"(?m)^FAILED\s+\S+::", text))
        or bool(re.search(r"(?i)> task :\S*test\S* failed", text))
    ):
        return "test_failure"
    if "build failed" in low:
        return "build_failure"
    return "command_error"


def _pick_headline(clean_text: str) -> str:
    lines = [ln.strip() for ln in clean_text.splitlines() if ln.strip() and not ln.strip().startswith("exit_code:")]
    concrete_patterns: tuple[re.Pattern[str], ...] = (
        re.compile(r"^e:\s+.+"),
        re.compile(r"(?:ModuleNotFoundError|ImportError|SyntaxError|IndentationError|NameError|TypeError|AssertionError|ValueError|RuntimeError|FileNotFoundError):.+"),
        re.compile(r"^\[ksp\]\s+.+"),
        re.compile(r"^.*Unresolved reference.+", re.IGNORECASE),
        re.compile(r"^FAILED\s+.+"),
        re.compile(r"^Caused by:\s+.+"),
    )
    for pat in concrete_patterns:
        for ln in lines:
            if pat.search(ln):
                return ln[:180]
    for pat in _HEADLINE_PATTERNS:
        for ln in lines:
            if pat.search(ln):
                return ln[:180]
    for ln in reversed(lines):
        if not ln.startswith("[stderr]") and not ln.startswith("..."):
            return ln[:180]
    return (lines[0][:180] if lines else "command failed")


_DIAG_LINE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^e:\s+"),
    re.compile(r"^\[ksp\]"),
    re.compile(r"^error\[E\d+\]"),
    re.compile(r"(?i)^(?:/.+|[A-Za-z0-9_./\-]+\.(?:kt|kts|java|xml|py|ts|tsx|js|rs|go|c|cpp|h)):\d+(?::\d+)?:\s*(?:error|warning|fatal)"),
    re.compile(r"^Caused by:"),
    re.compile(r"^\* What went wrong:"),
    re.compile(r"^>\s+(?:Could not|Execution failed|Task\s+\S+\s+FAILED|A failure occurred|Compilation error)"),
    re.compile(r"^Traceback \(most recent call last\):"),
    re.compile(r'^\s*File\s+"[^"]+",\s+line\s+\d+'),
    re.compile(r"^(?:[A-Za-z_]*Error|Exception):"),
    re.compile(r"^FAILED\s+"),
    re.compile(r"^E\s+"),
    re.compile(r"^\[(?:missing_files|preflight:)"),
    re.compile(r"^(?:Syntax|Stub|Import)\b"),
    re.compile(r"^\s*-\s+\S+:"),
)


def extract_compiler_diagnostics(raw_output: str, *, max_chars: int = 4200) -> str:
    """Scan full command output for concrete compiler/test diagnostics across all files."""
    clean = _strip_ansi(raw_output or "")
    if not clean.strip():
        return ""
    diag_lines: list[str] = []
    seen: set[str] = set()
    for raw_ln in clean.splitlines():
        ln = raw_ln.rstrip()
        if not ln.strip():
            continue
        if any(p.search(ln) for p in _DIAG_LINE_PATTERNS):
            clipped = ln[:240]
            if clipped not in seen:
                seen.add(clipped)
                diag_lines.append(clipped)
    if not diag_lines:
        return clean[-max_chars:]

    locs = _extract_locations(clean, max_items=20)
    unique_files: list[str] = []
    seen_f: set[str] = set()
    for loc in locs:
        fp = loc.rsplit(":", 1)[0]
        if fp not in seen_f:
            seen_f.add(fp)
            unique_files.append(fp)

    out_lines: list[str] = []
    if unique_files:
        out_lines.append(
            f"[diagnostics_summary] {len(diag_lines)} diagnostic line(s) across {len(unique_files)} file(s): {', '.join(unique_files[:10])}"
        )
    total = sum(len(x) + 1 for x in out_lines)
    for idx, ln in enumerate(diag_lines):
        if total + len(ln) + 1 > max_chars:
            rem = len(diag_lines) - idx
            if rem > 0:
                out_lines.append(f"... (+{rem} more diagnostic lines)")
            break
        out_lines.append(ln)
        total += len(ln) + 1
    return "\n".join(out_lines)


def _suggest_action(error_type: str, clean_text: str, locations: list[str]) -> str:
    low = clean_text.lower()
    loc_hint = f" at {locations[0]}" if locations else ""
    if error_type == "command_not_found":
        if "gradle" in low:
            return "Install Gradle into `~/.local/opt/gradle-<ver>` with symlink `~/.local/bin/gradle`, or use `./gradlew`."
        if "docker" in low:
            return "Use `podman` instead of `docker` on this host."
        if "pip3" in low:
            return "Use `uv pip` or `python3 -m pip` instead of `pip3`."
        if "bun" in low:
            return "Use `pnpm` or `npm` instead of `bun`."
        return "Verify the binary is installed in `PATH` or `~/.local/bin/`, or install it locally in user space."
    if error_type == "permission_denied":
        return "Avoid root/system paths; write inside workspace or `~/.local/` (or ask user if elevation is truly needed)."
    if error_type == "syntax_error":
        return f"Inspect and fix the syntax issue{loc_hint}, then re-run verification."
    if error_type == "import_error":
        return f"Check module path, virtualenv interpreter, or missing local export{loc_hint}."
    if error_type == "unresolved_ref":
        return f"Check imports and symbol definitions{loc_hint} before retrying."
    if error_type == "missing_package":
        return "Install the dependency locally (`uv`, `pnpm`, or `~/.local/opt/`) rather than via system `dnf`."
    if error_type == "test_failure":
        return f"Read the failing assertion{loc_hint} and fix the root cause (do not weaken the test)."
    if error_type == "timeout":
        return "Narrow the command scope, avoid interactive/GUI launches, or raise `timeout_s` if legitimately slow."
    if error_type == "build_failure":
        return f"Fix the first compiler/build error{loc_hint} and re-run the build."
    return f"Inspect the headline error{loc_hint} and retrieve full output if needed."


def build_error_receipt(
    tool_name: str,
    raw_output: str,
    *,
    exit_code: int | None = None,
    ref_id: str | None = None,
) -> dict[str, Any]:
    """Parse a failing tool output into a compact, structured ACI error receipt."""
    clean = _strip_ansi(raw_output)
    ec = exit_code
    if ec is None:
        m = _EXIT_CODE_RE.search(clean)
        if m:
            try:
                ec = int(m.group(1))
            except ValueError:
                ec = None
    locations = _extract_locations(clean)
    error_type = _classify_error(clean, ec)
    headline = _pick_headline(clean)
    suggestion = _suggest_action(error_type, clean, locations)
    return {
        "tool": tool_name,
        "exit_code": ec,
        "error_type": error_type,
        "locations": locations,
        "headline": headline,
        "suggested_action": suggestion,
        "raw_ref": ref_id or "",
    }


def format_error_receipt(receipt: dict[str, Any]) -> str:
    """Render an ACI error receipt as a tight, model-friendly diagnostic block."""
    ec = receipt.get("exit_code")
    ec_str = str(ec) if ec is not None else "unknown"
    lines = [
        "[aci_receipt]",
        f"tool: {receipt.get('tool', 'run_command')} | exit_code: {ec_str} | error_type: {receipt.get('error_type', 'command_error')}",
    ]
    locs = receipt.get("locations") or []
    if locs:
        lines.append(f"locations: {', '.join(str(x) for x in locs[:6])}")
    headline = str(receipt.get("headline") or "").strip()
    if headline:
        lines.append(f"headline: {headline}")
    action = str(receipt.get("suggested_action") or "").strip()
    if action:
        lines.append(f"suggested_action: {action}")
    raw_ref = str(receipt.get("raw_ref") or "").strip()
    if raw_ref:
        lines.append(f"raw_ref: {raw_ref} (call retrieve_raw(ref_id=\"{raw_ref}\") for full output)")
    return "\n".join(lines)
