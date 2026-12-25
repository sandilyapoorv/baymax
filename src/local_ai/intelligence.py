"""Frontier intelligence harness modules for Baymax (0 extra RAM).

Includes:
1. Isolated `spawn_worker` subagent execution (prevents context rot).
2. `/deep` test-time compute (Adversarial Critic + Best-of-2 Judge/Synthesizer).
3. Execution-verified diff digest & verify-and-repair TDD nudges.
4. Symbol-level AST/structural code reader (`read_symbol`, `find_references`).
"""

from __future__ import annotations

import ast
import asyncio
import contextlib
import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any, Awaitable, Callable

from .client import recover_tool_calls_from_text, repair_tool_json_args
from .formatting import normalize_markdown_reply

_SKIP_DIRS = frozenset({".git", ".venv", "venv", "node_modules", "__pycache__", ".pytest_cache", ".run"})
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
_BRACE_EXTS = frozenset({".c", ".h", ".cpp", ".hpp", ".cc", ".cxx", ".js", ".jsx", ".ts", ".tsx", ".go", ".rs", ".java"})

WORKER_READ_ONLY_TOOLS: frozenset[str] = frozenset(
    {
        "read_symbol",
        "find_references",
        "read_file",
        "search_files",
        "list_dir",
        "kb_search",
        "web_search",
        "fetch_url",
        "web_research",
    }
)
WORKER_EDIT_TOOLS: frozenset[str] = WORKER_READ_ONLY_TOOLS | frozenset(
    {"write_file", "edit_file", "multi_edit", "run_checks"}
)

WORKER_SYSTEM_PROMPT = (
    "You are an isolated Baymax specialist worker executing ONE focused subtask.\n"
    "Rules:\n"
    "- Work strictly inside the delegated task using provided tools surgically (`read_symbol`, `find_references` first).\n"
    "- Never fabricate tool outputs or file contents.\n"
    "- Return ONLY a crisp, structured report (<= 350 words) with exact `file:line` citations, findings, or edits made."
)

# ---------------------------------------------------------------------------
# Upgrade #4: Symbol-level AST & structural code reader
# ---------------------------------------------------------------------------


def _py_format_signature(node: ast.AST) -> str:
    if isinstance(node, ast.ClassDef):
        bases = [ast.unparse(b) for b in node.bases] if node.bases else []
        return f"class {node.name}({', '.join(bases)})" if bases else f"class {node.name}"
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        prefix = "async def " if isinstance(node, ast.AsyncFunctionDef) else "def "
        try:
            args_s = ast.unparse(node.args)
        except Exception:
            args_s = "..."
        ret_s = ""
        if node.returns is not None:
            try:
                ret_s = f" -> {ast.unparse(node.returns)}"
            except Exception:
                ret_s = ""
        return f"{prefix}{node.name}({args_s}){ret_s}"
    return ""


def _py_collect_calls(node: ast.AST, limit: int = 24) -> list[str]:
    seen: list[str] = []
    seen_set: set[str] = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call):
            name = ""
            if isinstance(sub.func, ast.Name):
                name = sub.func.id
            elif isinstance(sub.func, ast.Attribute):
                name = sub.func.attr
            if name and name not in seen_set:
                seen_set.add(name)
                seen.append(name)
                if len(seen) >= limit:
                    break
    return seen


def _extract_python_symbol(
    path: Path,
    text: str,
    symbol: str,
    *,
    include_context_lines: int = 0,
    max_chars: int = 5500,
) -> dict[str, Any]:
    lines = text.splitlines()
    try:
        tree = ast.parse(text, filename=str(path))
    except SyntaxError as exc:
        return {"found": False, "path": str(path), "symbol": symbol, "error": f"SyntaxError: {exc}"}

    entries: list[tuple[str, ast.AST]] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            entries.append((node.name, node))
            if isinstance(node, ast.ClassDef):
                for item in node.body:
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        entries.append((f"{node.name}.{item.name}", item))
                        entries.append((item.name, item))

    sym_clean = symbol.strip()
    target_match: tuple[str, ast.AST] | None = None
    for full_name, node in entries:
        if full_name == sym_clean:
            target_match = (full_name, node)
            break
    if target_match is None:
        low = sym_clean.lower()
        for full_name, node in entries:
            if full_name.lower() == low:
                target_match = (full_name, node)
                break

    if target_match is None:
        sym_low = sym_clean.lower()
        all_names: list[str] = []
        seen_n: set[str] = set()
        for full_name, _ in entries:
            if full_name not in seen_n:
                seen_n.add(full_name)
                all_names.append(full_name)
        all_names.sort(key=lambda n: (0 if sym_low in n.lower() else 1, abs(len(n) - len(sym_clean)), n.lower()))
        return {
            "found": False,
            "path": str(path),
            "symbol": sym_clean,
            "suggestions": all_names[:8],
        }

    matched_name, node = target_match
    decs = getattr(node, "decorator_list", None) or []
    start_line = min([getattr(node, "lineno", 1)] + [getattr(d, "lineno", getattr(node, "lineno", 1)) for d in decs])
    end_line = int(getattr(node, "end_lineno", start_line) or start_line)
    ctx_start = max(1, start_line - max(0, include_context_lines))
    ctx_end = min(len(lines), end_line + max(0, include_context_lines))
    numbered = "\n".join(f"{i}: {lines[i - 1]}" for i in range(ctx_start, ctx_end + 1))
    truncated = False
    if len(numbered) > max_chars:
        numbered = numbered[:max_chars] + f"\n... [truncated at {max_chars} chars]"
        truncated = True
    return {
        "found": True,
        "path": str(path),
        "symbol": matched_name,
        "kind": type(node).__name__,
        "start_line": start_line,
        "end_line": end_line,
        "signature": _py_format_signature(node),
        "calls": _py_collect_calls(node),
        "truncated": truncated,
        "source": numbered,
    }


def _collect_brace_symbols(lines: list[str]) -> list[tuple[str, int, str]]:
    """Heuristic definition finder for C/C++/JS/TS/Go/Rust/Java."""
    found: list[tuple[str, int, str]] = []
    patterns: list[tuple[str, re.Pattern[str]]] = [
        ("class", re.compile(r"^\s*(?:export\s+)?(?:default\s+)?(?:abstract\s+)?(?:public\s+|private\s+|protected\s+)?class\s+([A-Za-z_]\w*)")),
        ("struct", re.compile(r"^\s*(?:typedef\s+)?(?:struct|union|enum)\s+([A-Za-z_]\w*)")),
        ("interface", re.compile(r"^\s*(?:export\s+)?interface\s+([A-Za-z_]\w*)")),
        ("fn", re.compile(r"^\s*(?:export\s+)?(?:async\s+)?(?:function|func|fn)\s+([A-Za-z_]\w*)\s*[\(\<]")),
        (
            "fn",
            re.compile(
                r"^\s*(?:static\s+|inline\s+|extern\s+|const\s+|virtual\s+|unsigned\s+|signed\s+)*"
                r"(?:[A-Za-z_][\w:<>*&\s]*?)\s+\**([A-Za-z_]\w*)\s*\([^;]*$"
            ),
        ),
    ]
    kw_skip = frozenset({"if", "for", "while", "switch", "return", "sizeof", "catch", "else", "do", "new", "typedef"})
    for idx, line in enumerate(lines, start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith(("//", "/*", "*", "#")):
            continue
        code_only = re.sub(r"//.*$", "", stripped).strip()
        for kind, pat in patterns:
            m = pat.match(line)
            if not m:
                continue
            name = m.group(1)
            if name in kw_skip:
                continue
            if code_only.endswith(";"):
                # Skip plain forward declarations, prototypes, and calls ending in ';'.
                continue
            if kind == "fn" and "(" in code_only and ")" not in code_only:
                # Multi-line signature: skip if a later line closes with ';' before '{'.
                look = " ".join(
                    re.sub(r"//.*$", "", lines[k]).strip()
                    for k in range(idx, min(len(lines), idx + 6))
                )
                semi_i = look.find(";")
                brace_i = look.find("{")
                if semi_i != -1 and (brace_i == -1 or semi_i < brace_i):
                    continue
            found.append((name, idx, kind))
            break
    return found


def _extract_brace_symbol(
    path: Path,
    text: str,
    symbol: str,
    *,
    include_context_lines: int = 0,
    max_chars: int = 5500,
) -> dict[str, Any]:
    lines = text.splitlines()
    sym_clean = symbol.strip()
    defs = _collect_brace_symbols(lines)

    # Also match `typedef struct { ... } Name;`
    td_pat = re.compile(r"\}\s*([A-Za-z_]\w*)\s*;")
    for idx, line in enumerate(lines, start=1):
        tm = td_pat.search(line)
        if tm:
            defs.append((tm.group(1), idx, "typedef"))

    hit: tuple[str, int, str] | None = None
    for name, ln, kind in defs:
        if name == sym_clean:
            hit = (name, ln, kind)
            break
    if hit is None:
        low = sym_clean.lower()
        for name, ln, kind in defs:
            if name.lower() == low:
                hit = (name, ln, kind)
                break

    if hit is None:
        # Fallback regex only for real function definitions (with '{' on this or next line).
        fallback_re = re.compile(rf"\b{re.escape(sym_clean)}\b\s*\(")
        for idx, line in enumerate(lines, start=1):
            st = re.sub(r"//.*$", "", line).strip()
            nxt = re.sub(r"//.*$", "", lines[idx]).strip() if idx < len(lines) else ""
            if (
                fallback_re.search(st)
                and not st.startswith(("//", "/*", "*", "return ", "if ", "for ", "while "))
                and not st.endswith(";")
                and ("{" in st or nxt.startswith("{"))
            ):
                hit = (sym_clean, idx, "fn")
                break

    if hit is None:
        sym_low = sym_clean.lower()
        names = list(dict.fromkeys(n for n, _, _ in defs))
        names.sort(key=lambda n: (0 if sym_low in n.lower() else 1, abs(len(n) - len(sym_clean)), n.lower()))
        return {
            "found": False,
            "path": str(path),
            "symbol": sym_clean,
            "suggestions": names[:8],
        }

    matched_name, start_line, kind = hit
    if kind == "typedef":
        # Walk backwards to find matching opening brace.
        depth = 0
        s_ln = start_line
        for ln in range(start_line, 0, -1):
            depth += lines[ln - 1].count("}") - lines[ln - 1].count("{")
            if depth <= 0 and "{" in lines[ln - 1]:
                s_ln = ln
                break
        start_line = s_ln
        end_line = hit[1]
    else:
        depth = 0
        saw_open = False
        end_line = min(len(lines), start_line + 120)
        for ln in range(start_line, min(len(lines), start_line + 260) + 1):
            txt_ln = lines[ln - 1]
            # Ignore braces inside simple single-line comments.
            code_part = txt_ln.split("//", 1)[0]
            opens = code_part.count("{")
            closes = code_part.count("}")
            if opens:
                saw_open = True
            depth += opens - closes
            if saw_open and depth <= 0:
                end_line = ln
                break
            if not saw_open and ";" in code_part:
                end_line = ln
                break

    ctx_start = max(1, start_line - max(0, include_context_lines))
    ctx_end = min(len(lines), end_line + max(0, include_context_lines))
    numbered = "\n".join(f"{i}: {lines[i - 1]}" for i in range(ctx_start, ctx_end + 1))
    truncated = False
    if len(numbered) > max_chars:
        numbered = numbered[:max_chars] + f"\n... [truncated at {max_chars} chars]"
        truncated = True
    return {
        "found": True,
        "path": str(path),
        "symbol": matched_name,
        "kind": kind,
        "start_line": start_line,
        "end_line": end_line,
        "signature": lines[start_line - 1].strip()[:180],
        "truncated": truncated,
        "source": numbered,
    }


def extract_symbol_source(
    path: Path,
    symbol: str,
    *,
    include_context_lines: int = 0,
    max_chars: int = 5500,
) -> dict[str, Any]:
    """Extract only the exact symbol definition (plus brief context) from a source file."""
    target = path.resolve()
    if not target.is_file():
        return {"found": False, "path": str(target), "symbol": symbol, "error": f"file not found: {target}"}
    try:
        text = target.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        return {"found": False, "path": str(target), "symbol": symbol, "error": str(exc)}
    if target.suffix.lower() == ".py":
        return _extract_python_symbol(
            target, text, symbol, include_context_lines=include_context_lines, max_chars=max_chars
        )
    if target.suffix.lower() in _BRACE_EXTS:
        return _extract_brace_symbol(
            target, text, symbol, include_context_lines=include_context_lines, max_chars=max_chars
        )
    # Generic fallback: search word boundary and return small window.
    lines = text.splitlines()
    pat = re.compile(rf"\b{re.escape(symbol.strip())}\b")
    for idx, line in enumerate(lines, start=1):
        if pat.search(line):
            s_ln = max(1, idx - include_context_lines)
            e_ln = min(len(lines), idx + 35)
            numbered = "\n".join(f"{i}: {lines[i - 1]}" for i in range(s_ln, e_ln + 1))[:max_chars]
            return {
                "found": True,
                "path": str(target),
                "symbol": symbol.strip(),
                "kind": "match",
                "start_line": idx,
                "end_line": e_ln,
                "signature": line.strip()[:180],
                "truncated": False,
                "source": numbered,
            }
    return {"found": False, "path": str(target), "symbol": symbol.strip(), "suggestions": []}


def find_symbol_references(symbol: str, root: Path, *, max_hits: int = 40) -> dict[str, Any]:
    """Find definitions, imports, and references to `symbol` under `root`."""
    sym = symbol.strip()
    if not sym:
        return {"symbol": sym, "total_hits": 0, "files_matched": 0, "hits": [], "error": "symbol cannot be empty"}
    word_re = re.compile(rf"\b{re.escape(sym)}\b")
    def_re = re.compile(
        rf"^\s*(?:async\s+def|def|class|struct|enum|interface|function|func|fn|typedef\s+struct)\s+{re.escape(sym)}\b"
        rf"|^\s*(?!return\b|if\b|for\b|while\b|switch\b|else\b|case\b|throw\b|await\b|yield\b)"
        rf"(?:static\s+|inline\s+|extern\s+|const\s+|virtual\s+)*[\w:<>*&\s]+\s+\**{re.escape(sym)}\s*\([^;]*$"
    )
    imp_re = re.compile(rf"^\s*(?:from\s+\S+\s+import|import|#include|use\s+).*?\b{re.escape(sym)}\b")

    base = root.resolve()
    files: list[Path] = []
    if base.is_file():
        files = [base]
    elif base.is_dir():
        for dirpath, dirnames, filenames in os.walk(base):
            dirnames[:] = sorted(d for d in dirnames if d not in _SKIP_DIRS)
            for fn in sorted(filenames):
                fp = Path(dirpath) / fn
                if fp.suffix.lower() in _BINARY_SUFFIXES:
                    continue
                files.append(fp)

    hits: list[dict[str, Any]] = []
    matched_files: set[str] = set()
    total_hits = 0
    for fp in files:
        try:
            if fp.stat().st_size > 1_500_000:
                continue
            text = fp.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if sym not in text:
            continue
        rel = str(fp.relative_to(base)) if base.is_dir() else fp.name
        for ln_no, line in enumerate(text.splitlines(), start=1):
            if not word_re.search(line):
                continue
            total_hits += 1
            matched_files.add(rel)
            if len(hits) < max_hits:
                if def_re.search(line):
                    kind = "definition"
                elif imp_re.search(line):
                    kind = "import"
                else:
                    kind = "reference"
                hits.append({"file": rel, "line": ln_no, "kind": kind, "text": line.strip()[:160]})
    return {
        "symbol": sym,
        "total_hits": total_hits,
        "files_matched": len(matched_files),
        "truncated": total_hits > len(hits),
        "hits": hits,
    }


# ---------------------------------------------------------------------------
# Upgrade #1: Isolated `spawn_worker` subagent execution
# ---------------------------------------------------------------------------


async def run_isolated_worker(
    *,
    task: str,
    role: str = "worker",
    mode: str = "read_only",
    max_steps: int = 4,
    focus_paths: list[str] | None = None,
    cwd: Path,
    client: Any,
    model: str,
    inference_lock: asyncio.Lock,
    policy: Any,
    tool_executor: Callable[..., Awaitable[Any]],
    tool_schemas_fn: Callable[[], list[dict[str, Any]]],
    on_progress: Callable[[str], None] | None = None,
    max_tokens: int | None = 1600,
) -> dict[str, Any]:
    """Run a bounded subtask in a fresh zero-noise context sharing the existing engine slot."""
    eff_mode = "edit" if str(mode).strip().lower() == "edit" else "read_only"
    allowed_names = WORKER_EDIT_TOOLS if eff_mode == "edit" else WORKER_READ_ONLY_TOOLS
    # Hard recursion guard: never expose `spawn_worker` to a worker.
    worker_tools = [
        t
        for t in tool_schemas_fn()
        if str((t.get("function") or {}).get("name") or "") in allowed_names
        and str((t.get("function") or {}).get("name") or "") != "spawn_worker"
    ]
    steps_cap = max(1, min(6, int(max_steps or 4)))
    focus_note = f"\nFocus paths: {', '.join(focus_paths[:6])}" if focus_paths else ""
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": WORKER_SYSTEM_PROMPT},
        {"role": "user", "content": f"[cwd: {cwd} | role: {role} | mode: {eff_mode}]{focus_note}\nTask: {task.strip()}"},
    ]

    tools_used: list[str] = []
    final_summary = ""
    steps_run = 0
    for step in range(steps_cap):
        steps_run = step + 1
        if on_progress is not None:
            on_progress(f"worker [{role}] step {steps_run}/{steps_cap}...")
        eff_think = "low" if step == 0 else "off"
        content_buf = ""
        tool_calls: list[dict[str, Any]] = []
        async with inference_lock:
            async with contextlib.aclosing(
                client.stream_chat(
                    model=model,
                    messages=messages,
                    thinking_level=eff_think,
                    tools=worker_tools if step < steps_cap - 1 else None,
                    temperature=0.15,
                    max_tokens=max_tokens,
                )
            ) as stream:
                async for ev in stream:
                    if ev.kind == "content":
                        content_buf += ev.text
                    elif ev.kind == "tool_calls":
                        tool_calls = ev.tool_calls
        if not tool_calls and content_buf and step < steps_cap - 1:
            cleaned, recovered = recover_tool_calls_from_text(content_buf)
            if recovered:
                content_buf = cleaned
                tool_calls = recovered

        if not tool_calls:
            final_summary = normalize_markdown_reply(content_buf).strip()
            break

        messages.append({"role": "assistant", "content": content_buf or None, "tool_calls": tool_calls})
        for tc in tool_calls:
            fn = tc.get("function") or {}
            t_name = str(fn.get("name") or "")
            raw_args = fn.get("arguments") or "{}"
            parsed_args, parse_err = repair_tool_json_args(raw_args)
            if parse_err is not None or parsed_args is None:
                out = parse_err or "Error: invalid JSON args"
            elif t_name not in allowed_names or t_name == "spawn_worker":
                out = f"Error: worker tool `{t_name}` is not permitted in mode={eff_mode}."
            else:
                decision = policy.check(t_name, parsed_args) if policy is not None else "allow"
                if decision != "allow":
                    out = f"Error: tool `{t_name}` blocked by permission policy ({decision})."
                else:
                    if on_progress is not None:
                        on_progress(f"worker [{role}] -> {t_name}")
                    res = await tool_executor(t_name, parsed_args)
                    out = str(getattr(res, "output", res))
                    if len(out) > 4500:
                        out = out[:4500] + "\n... [worker output trimmed]"
                    if t_name not in tools_used:
                        tools_used.append(t_name)
            messages.append({"role": "tool", "tool_call_id": tc.get("id") or f"wc_{step}", "name": t_name, "content": out})
    else:
        final_summary = normalize_markdown_reply(content_buf).strip() if content_buf else "(worker reached max steps)"

    return {
        "ok": True,
        "role": role,
        "mode": eff_mode,
        "steps": steps_run,
        "tools_used": tools_used,
        "summary": (final_summary or "(no summary returned)")[:2400],
    }


# ---------------------------------------------------------------------------
# Upgrade #2: `/deep` Adversarial Critic & Best-of-2 Test-Time Compute
# ---------------------------------------------------------------------------


def parse_critic_verdict(raw: str) -> tuple[bool, list[str]]:
    """Parse `VERDICT: PASS` vs `VERDICT: REVISE` and extract bullet flaw items."""
    text = (raw or "").strip()
    if not text:
        return True, []
    upper = text.upper()
    revise = bool(re.search(r"VERDICT\s*:\s*REVISE\b", upper))
    passed = bool(re.search(r"VERDICT\s*:\s*PASS\b", upper)) and not revise
    flaws: list[str] = []
    for line in text.splitlines():
        st = line.strip()
        if re.match(r"^(?:[-*•]|\d+[.)])\s+", st):
            cleaned = re.sub(r"^(?:[-*•]|\d+[.)])\s+", "", st).strip()
            if cleaned and "VERDICT:" not in cleaned.upper():
                flaws.append(cleaned)
    if not revise and not passed:
        # Conservative fallback: only trigger rewrite if concrete bullet flaws were listed.
        return len(flaws) == 0, flaws
    return passed, flaws


async def run_adversarial_critic(
    *,
    user_prompt: str,
    draft: str,
    evidence_digest: str = "",
    client: Any,
    model: str,
    inference_lock: asyncio.Lock,
) -> dict[str, Any]:
    """Attack a draft answer to catch bugs, wrong assumptions, and missing requirements."""
    ev_block = f"\n\nTool evidence / diff:\n{evidence_digest[:3200]}" if evidence_digest.strip() else ""
    msgs = [
        {
            "role": "system",
            "content": (
                "You are a strict adversarial technical reviewer. Find concrete bugs, logic/math errors, "
                "missing requirements, wrong assumptions, or contradictions with tool evidence.\n"
                "Do NOT nitpick style. Output EXACTLY:\n"
                "VERDICT: PASS\n"
                "or:\n"
                "VERDICT: REVISE\n"
                "- <concrete flaw 1>\n"
                "- <concrete flaw 2>"
            ),
        },
        {
            "role": "user",
            "content": f"User request:\n{user_prompt[:1800]}\n\nDraft answer:\n{draft[:4200]}{ev_block}",
        },
    ]
    out = ""
    async with inference_lock:
        async with contextlib.aclosing(
            client.stream_chat(
                model=model,
                messages=msgs,
                thinking_level="low",
                tools=None,
                temperature=0.15,
                max_tokens=550,
            )
        ) as stream:
            async for ev in stream:
                if ev.kind == "content":
                    out += ev.text
    passed, flaws = parse_critic_verdict(out)
    return {"passed": passed, "flaws": flaws, "raw": out.strip()}


async def refine_from_critique(
    *,
    user_prompt: str,
    draft: str,
    flaws: list[str],
    evidence_digest: str = "",
    client: Any,
    model: str,
    inference_lock: asyncio.Lock,
    max_tokens: int | None = 2200,
) -> str:
    """Rewrite a draft answer fixing every verified flaw caught by the adversarial critic."""
    flaw_lines = "\n".join(f"- {f}" for f in flaws)
    ev_block = f"\n\nTool evidence / diff:\n{evidence_digest[:3200]}" if evidence_digest.strip() else ""
    msgs = [
        {
            "role": "system",
            "content": (
                "Revise the draft answer so EVERY flaw listed by the reviewer is fixed cleanly and accurately. "
                "Keep all verified facts intact, output clean markdown, and do NOT mention the reviewer."
            ),
        },
        {
            "role": "user",
            "content": (
                f"User request:\n{user_prompt[:1800]}\n\n"
                f"Draft answer:\n{draft[:4200]}\n\n"
                f"Flaws to fix:\n{flaw_lines}{ev_block}"
            ),
        },
    ]
    out = ""
    async with inference_lock:
        async with contextlib.aclosing(
            client.stream_chat(
                model=model,
                messages=msgs,
                thinking_level="off",
                tools=None,
                temperature=0.2,
                max_tokens=max_tokens,
            )
        ) as stream:
            async for ev in stream:
                if ev.kind == "content":
                    out += ev.text
    refined = normalize_markdown_reply(out).strip()
    return refined or draft


async def run_best_of_two(
    *,
    user_prompt: str,
    context_messages: list[dict[str, Any]] | None = None,
    client: Any,
    model: str,
    inference_lock: asyncio.Lock,
    max_tokens: int | None = 1800,
) -> dict[str, Any]:
    """Generate two diverse candidate solutions and let a strict judge pick/merge the winner."""
    base_msgs = list(context_messages or [])

    async def _gen_candidate(temp: float, suffix: str) -> str:
        msgs = [*base_msgs, {"role": "user", "content": f"{user_prompt}{suffix}"}]
        buf = ""
        async with inference_lock:
            async with contextlib.aclosing(
                client.stream_chat(
                    model=model,
                    messages=msgs,
                    thinking_level="low",
                    tools=None,
                    temperature=temp,
                    max_tokens=max_tokens,
                )
            ) as stream:
                async for ev in stream:
                    if ev.kind == "content":
                        buf += ev.text
        return normalize_markdown_reply(buf).strip()

    cand_a = await _gen_candidate(0.2, "")
    cand_b = await _gen_candidate(
        0.65,
        "\n\n[Alternative pass: consider a different angle, edge cases, or a cleaner design than the most obvious approach.]",
    )

    judge_msgs = [
        {
            "role": "system",
            "content": (
                "You are an impartial technical judge. Compare Candidate A and Candidate B for correctness, "
                "completeness, and edge-case handling. Start line 1 with EXACTLY `WINNER: A`, `WINNER: B`, or `WINNER: MERGED`, "
                "followed by the complete final best answer."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Prompt:\n{user_prompt[:1800]}\n\n"
                f"=== Candidate A ===\n{cand_a[:3200]}\n\n"
                f"=== Candidate B ===\n{cand_b[:3200]}"
            ),
        },
    ]
    judged = ""
    async with inference_lock:
        async with contextlib.aclosing(
            client.stream_chat(
                model=model,
                messages=judge_msgs,
                thinking_level="off",
                tools=None,
                temperature=0.1,
                max_tokens=max_tokens,
            )
        ) as stream:
            async for ev in stream:
                if ev.kind == "content":
                    judged += ev.text

    j_txt = judged.strip()
    winner = "A"
    m = re.match(r"^\s*WINNER\s*:\s*(A|B|MERGED)\b[^\n]*\n?", j_txt, re.IGNORECASE)
    if m:
        winner = m.group(1).upper()
        final = normalize_markdown_reply(j_txt[m.end() :]).strip()
    else:
        final = normalize_markdown_reply(j_txt).strip()
    if not final:
        final = cand_a or cand_b
    return {"winner": winner, "final": final, "candidates": [cand_a, cand_b]}


# ---------------------------------------------------------------------------
# Upgrade #3: Execution-verified diff digest & verify-and-repair TDD nudge
# ---------------------------------------------------------------------------


def collect_diff_digest(cwd: Path, edited_files: list[str], *, max_chars: int = 2400) -> str:
    """Return a bounded `git diff` digest for `edited_files` (empty string outside git)."""
    if not edited_files:
        return ""
    argv = ["git", "diff", "--no-color", "--unified=2", "--", *edited_files[:12]]
    try:
        proc = subprocess.run(
            argv,
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=5.0,
            stdin=subprocess.DEVNULL,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    diff = (proc.stdout or "").strip()
    if not diff:
        return ""
    if len(diff) > max_chars:
        diff = diff[:max_chars] + "\n... [diff truncated]"
    return diff


def build_repair_nudge(
    attempt: int,
    max_attempts: int,
    failed_summary: str,
    failed_tail: str,
    diff_digest: str = "",
) -> str:
    """Build a crisp verify-and-repair instruction from failed test/check output and diff."""
    diff_sec = f"\n\nCurrent git diff:\n```diff\n{diff_digest}\n```" if diff_digest else ""
    return (
        f"[Verify-and-Repair Loop {attempt}/{max_attempts}: `{failed_summary}` FAILED after edits. "
        f"Inspect the failure below, fix the root cause surgically (use `read_symbol`/`edit_file`), "
        f"and re-run `run_checks` or the failing test command until green before answering.]\n"
        f"Failure tail:\n```\n{failed_tail[-1200:]}\n```{diff_sec}"
    )
