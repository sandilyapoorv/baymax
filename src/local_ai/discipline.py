"""Phase 3 discipline engine for Baymax (hard-enforced in code, 0 extra RAM).

Covers:
  - `PhaseGuard` + `GATES.json` (`superpowers` + `agent-skills` + `unlazy`):
    Typed turn state machine enforcing read-before-edit and executable check
    receipts before declaring completion on coding/project tasks (bypassed on
    quick chat & `[system]` one-liners).
  - Diff Complexity Budget + `TurnBandTracker` (`dietrichgebert/ponytail`):
    Counts net LOC, new definitions, new imports/dependencies, and checks
    `kb.db` for existing reusable helpers before duplicating code.
  - Parked-KV Goldfish Reviewer (`google/elephant-goldfish-model`):
    Zero-context blind JSON review (`GOLDFISH_SCHEMA`, enforced via Phase 1
    GBNF) that leverages `qwen36.c`'s automatic `q36_park` / `q36_park_decide`
    so the long-context Elephant stays parked in RAM and resumes immediately.
"""

from __future__ import annotations

import ast
import contextlib
import json
import os
import re
import signal
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, Sequence

PhaseName = Literal["discover", "plan_gates", "implement", "verify", "review", "done"]

_CODE_EXTS = frozenset({".py", ".c", ".h", ".cpp", ".hpp", ".cc", ".js", ".jsx", ".ts", ".tsx", ".go", ".rs", ".sh"})
_GATES_FILENAME = ".baymax-gates.json"

GATES_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "gates": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "cmd": {"type": "string"},
                    "expect_exit": {"type": "integer"},
                    "expect_regex": {"type": "string"},
                },
                "required": ["id", "cmd", "expect_exit", "expect_regex"],
            },
            "minItems": 1,
        }
    },
    "required": ["gates"],
}

GOLDFISH_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "passed": {"type": "boolean"},
        "blind_risks": {"type": "array", "items": {"type": "string"}},
        "missing_checks": {"type": "array", "items": {"type": "string"}},
        "simplify_note": {"type": "string"},
    },
    "required": ["passed", "blind_risks", "missing_checks", "simplify_note"],
}

GOLDFISH_SYSTEM_PROMPT = (
    "You are Goldfish, a zero-context blind code & spec reviewer.\n"
    "You have NO chat history and NO attachment to the author's choices.\n"
    "Inspect ONLY the provided diff/spec and acceptance gates. Return strict JSON:\n"
    "- passed: true only if no serious bug, missing edge case, or unverified claim exists.\n"
    "- blind_risks: concrete bugs, broken invariants, or hidden assumptions (max 4 short items).\n"
    "- missing_checks: concrete checks/tests not yet proven (max 4 short items).\n"
    "- simplify_note: one crisp sentence if the change is over-engineered, else empty string."
)


# ---------------------------------------------------------------------------
# 1. GATES.json acceptance ledger (unlazy + superpowers verification gate)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class GateSpec:
    id: str
    cmd: str
    expect_exit: int = 0
    expect_regex: str = ""


@dataclass(frozen=True)
class GateResult:
    id: str
    cmd: str
    exit_code: int
    passed: bool
    reason: str
    output_tail: str


@dataclass(frozen=True)
class GateReport:
    results: tuple[GateResult, ...] = ()

    @property
    def all_passed(self) -> bool:
        return bool(self.results) and all(r.passed for r in self.results)

    def summary(self) -> str:
        ok_n = sum(1 for r in self.results if r.passed)
        bad = [f"{r.id}({r.reason})" for r in self.results if not r.passed]
        if bad:
            return f"{ok_n}/{len(self.results)} gates passed | failed: {', '.join(bad[:4])}"
        return f"{ok_n}/{len(self.results)} gates passed"


def gates_file_path(cwd: Path) -> Path:
    return cwd.resolve() / _GATES_FILENAME


def save_gates(cwd: Path, gates: Sequence[GateSpec], *, path: Path | None = None) -> Path:
    target = path or gates_file_path(cwd)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "gates": [asdict(g) for g in gates],
    }
    target.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return target


def load_gates(cwd: Path, *, path: Path | None = None) -> list[GateSpec]:
    target = path or gates_file_path(cwd)
    if not target.is_file():
        return []
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    raw_gates = data.get("gates") if isinstance(data, dict) else None
    if not isinstance(raw_gates, list):
        return []
    out: list[GateSpec] = []
    for i, item in enumerate(raw_gates, 1):
        if not isinstance(item, dict):
            continue
        cmd = str(item.get("cmd") or "").strip()
        if not cmd:
            continue
        gid = str(item.get("id") or f"gate_{i}").strip()[:40]
        raw_exp = item.get("expect_exit")
        if raw_exp is None:
            exp_exit = 0
        elif isinstance(raw_exp, bool) or isinstance(raw_exp, float):
            continue
        else:
            try:
                exp_exit = int(raw_exp)
            except (TypeError, ValueError):
                continue
        exp_re = str(item.get("expect_regex") or "").strip()
        out.append(GateSpec(id=gid, cmd=cmd, expect_exit=exp_exit, expect_regex=exp_re))
    return out


def verify_gates(
    cwd: Path,
    gates: Sequence[GateSpec],
    *,
    timeout_s: float = 45.0,
    sandbox_mode: str = "off",
) -> GateReport:
    from .harness import build_sandboxed_argv

    results: list[GateResult] = []
    for g in gates:
        argv, _used_bwrap = build_sandboxed_argv(g.cmd, cwd, sandbox_mode=sandbox_mode)
        proc: subprocess.Popen[str] | None = None
        try:
            proc = subprocess.Popen(
                argv,
                cwd=str(cwd),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                start_new_session=True,
            )
            stdout, stderr = proc.communicate(timeout=timeout_s)
            rc = int(proc.returncode if proc.returncode is not None else -1)
            combined = ((stdout or "") + ("\n" + stderr if stderr else "")).strip()
            tail = "\n".join(combined.splitlines()[-8:])[-600:]
            exit_ok = rc == g.expect_exit
            regex_ok = True
            reason = "ok"
            if not exit_ok:
                reason = f"exit={rc}!=expected:{g.expect_exit}"
            elif g.expect_regex:
                try:
                    regex_ok = bool(re.search(g.expect_regex, stdout or ""))
                    if not regex_ok:
                        reason = f"missing /{g.expect_regex}/"
                except re.error as exc:
                    regex_ok = False
                    reason = f"bad regex: {exc}"
            results.append(
                GateResult(
                    id=g.id,
                    cmd=g.cmd,
                    exit_code=rc,
                    passed=exit_ok and regex_ok,
                    reason=reason,
                    output_tail=tail,
                )
            )
        except subprocess.TimeoutExpired:
            if proc is not None:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except (ProcessLookupError, PermissionError, OSError):
                    proc.kill()
                try:
                    proc.communicate(timeout=2)
                except Exception:
                    pass
            results.append(GateResult(g.id, g.cmd, -1, False, f"timeout>{timeout_s:.0f}s", ""))
        except OSError as exc:
            results.append(GateResult(g.id, g.cmd, -1, False, str(exc)[:60], ""))
    return GateReport(tuple(results))


# ---------------------------------------------------------------------------
# 2. PhaseGuard typed state machine (superpowers + agent-skills + unlazy)
# ---------------------------------------------------------------------------

@dataclass
class PhaseGuard:
    """Tracks read -> implement -> verify -> review discipline for coding turns."""

    active: bool = True
    phase: PhaseName = "discover"
    read_files: set[str] = field(default_factory=set)
    edited_files: list[str] = field(default_factory=list)
    passed_check_after_last_edit: bool = False
    last_edit_seq: int = 0
    last_pass_seq: int = 0
    _seq: int = 0

    def record_read(self, path: str = "") -> None:
        if path:
            self.read_files.add(path)
        if self.phase == "discover":
            self.phase = "discover"

    def record_edit(self, path: str) -> None:
        self._seq += 1
        self.last_edit_seq = self._seq
        self.passed_check_after_last_edit = False
        if path not in self.edited_files:
            self.edited_files.append(path)
        self.phase = "implement"

    def record_check(self, passed: bool) -> None:
        self._seq += 1
        if passed:
            self.last_pass_seq = self._seq
            self.passed_check_after_last_edit = self.last_pass_seq >= self.last_edit_seq
            if self.edited_files:
                self.phase = "review"
        else:
            self.passed_check_after_last_edit = False
            self.phase = "verify"

    def code_edits(self) -> list[str]:
        return [f for f in self.edited_files if Path(f).suffix.lower() in _CODE_EXTS]

    def can_finish(self, *, gates: Sequence[GateSpec] = (), gate_report: GateReport | None = None) -> tuple[bool, str]:
        if not self.active:
            return True, ""
        c_edits = self.code_edits()
        if not c_edits:
            self.phase = "done"
            return True, ""
        if gates and (gate_report is None or not gate_report.all_passed):
            self.phase = "verify"
            return False, (
                f"GATES.json has {len(gates)} acceptance gate(s) not yet green "
                f"({gate_report.summary() if gate_report else 'not run'})"
            )
        if not self.passed_check_after_last_edit:
            self.phase = "verify"
            names = ", ".join(Path(f).name for f in c_edits[:3])
            return False, f"edited code ({names}) without a passing verification check after the last edit"
        self.phase = "done"
        return True, ""


# ---------------------------------------------------------------------------
# 3. Ponytail Diff Complexity Budget + TurnBandTracker
# ---------------------------------------------------------------------------

_PY_IMPORT_RE = re.compile(r"^\s*(?:from\s+([A-Za-z0-9_.]+)\s+import|import\s+([A-Za-z0-9_.]+))", re.MULTILINE)
_JS_IMPORT_RE = re.compile(r"""(?:from\s+["']([^"']+)["']|require\(\s*["']([^"']+)["']\s*\))""")
_C_INC_RE = re.compile(r'^\s*#\s*include\s+[<"]([^>"]+)[>"]', re.MULTILINE)
_DEF_RE = re.compile(r"^\s*(?:async\s+)?(?:def|class|function|fn)\s+([A-Za-z_]\w*)", re.MULTILINE)


@dataclass(frozen=True)
class DiffBudgetReport:
    added_lines: int
    removed_lines: int
    net_lines: int
    new_imports: tuple[str, ...]
    new_defs: tuple[str, ...]
    reuse_hints: tuple[str, ...]
    warnings: tuple[str, ...]

    def format_note(self) -> str:
        bits = [f"+{self.added_lines}/-{self.removed_lines}L (net {self.net_lines:+d})"]
        if self.new_imports:
            bits.append("new imports: " + ", ".join(self.new_imports[:4]))
        if self.reuse_hints:
            bits.append("existing helpers: " + ", ".join(self.reuse_hints[:3]))
        if self.warnings:
            bits.append("WARN: " + "; ".join(self.warnings))
        return "[ponytail: " + " | ".join(bits) + "]"


def _extract_imports(ext: str, text: str) -> set[str]:
    if ext == ".py":
        return {(m.group(1) or m.group(2)).split(".")[0] for m in _PY_IMPORT_RE.finditer(text)}
    if ext in (".js", ".jsx", ".ts", ".tsx"):
        return {m.group(1) or m.group(2) for m in _JS_IMPORT_RE.finditer(text)}
    if ext in (".c", ".h", ".cpp", ".hpp"):
        return {m.group(1) for m in _C_INC_RE.finditer(text)}
    return set()


def _extract_def_names(ext: str, text: str) -> set[str]:
    if ext == ".py":
        try:
            tree = ast.parse(text)
            return {n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))}
        except SyntaxError:
            pass
    return {m.group(1) for m in _DEF_RE.finditer(text)}


def audit_diff_budget(
    target: Path,
    old_text: str,
    new_text: str,
    *,
    kb: Any = None,
    max_net_lines: int = 120,
) -> DiffBudgetReport:
    """Measure diff complexity and surface reusable symbols already indexed in `kb.db`."""
    ext = target.suffix.lower()
    old_lines = old_text.splitlines()
    new_lines = new_text.splitlines()
    old_set = set(old_lines)
    new_set = set(new_lines)
    added = sum(1 for ln in new_lines if ln.strip() and ln not in old_set)
    removed = sum(1 for ln in old_lines if ln.strip() and ln not in new_set)
    net = len(new_lines) - len(old_lines)

    new_imps = sorted(_extract_imports(ext, new_text) - _extract_imports(ext, old_text))
    new_defs = sorted(_extract_def_names(ext, new_text) - _extract_def_names(ext, old_text))

    reuse_hints: list[str] = []
    if kb is not None and new_defs and hasattr(kb, "_connect"):
        try:
            with kb._connect() as conn:
                for dn in new_defs[:6]:
                    if len(dn) < 4 or dn.startswith("_"):
                        continue
                    stem = re.sub(r"(?:_v\d+|_new|_helper|_util|_impl|_copy|_alt|\d+)$", "", dn.lower()).strip("_")
                    pats = [f"%{dn.lower()}%"]
                    if len(stem) >= 4 and stem != dn.lower():
                        pats.append(f"%{stem}%")
                    for pat in pats:
                        rows = conn.execute(
                            "SELECT name, doc_path FROM symbols WHERE lower(name) LIKE ? AND doc_path != ? LIMIT 2",
                            (pat, str(target)),
                        ).fetchall()
                        for r in rows:
                            hint = f"{r['name']}@{Path(str(r['doc_path'])).name}"
                            if hint not in reuse_hints:
                                reuse_hints.append(hint)
        except Exception:
            pass

    warnings: list[str] = []
    if net > max_net_lines:
        warnings.append(f"large diff (+{net} net lines > {max_net_lines}; consider smaller surgical change)")
    if len(new_imps) >= 4:
        warnings.append(f"{len(new_imps)} new dependencies added")
    if reuse_hints and not old_text:
        warnings.append("similar symbol(s) already exist in workspace")

    return DiffBudgetReport(
        added_lines=added,
        removed_lines=removed,
        net_lines=net,
        new_imports=tuple(new_imps[:8]),
        new_defs=tuple(new_defs[:8]),
        reuse_hints=tuple(reuse_hints[:5]),
        warnings=tuple(warnings),
    )


@dataclass
class TurnBandTracker:
    """Tracks per-turn step, tool, token, Headroom savings, and diff spend (Ponytail Band)."""

    steps: int = 0
    tool_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    headroom_saved_chars: int = 0
    net_loc_delta: int = 0

    def summary(self) -> str:
        bits = [f"steps={self.steps}", f"tools={self.tool_calls}"]
        if self.prompt_tokens or self.completion_tokens:
            bits.append(f"tok={self.prompt_tokens}/{self.completion_tokens}")
        if self.headroom_saved_chars:
            bits.append(f"headroom_saved={self.headroom_saved_chars}ch")
        if self.net_loc_delta:
            bits.append(f"loc={self.net_loc_delta:+d}")
        return "Band(" + " · ".join(bits) + ")"


# ---------------------------------------------------------------------------
# 4. Parked-KV Goldfish Blind Reviewer (google/elephant-goldfish-model)
# ---------------------------------------------------------------------------

def parse_goldfish_verdict(raw: str) -> dict[str, Any]:
    txt = (raw or "").strip()
    if not txt:
        return {
            "passed": False,
            "blind_risks": ["empty review response"],
            "missing_checks": [],
            "simplify_note": "",
            "raw": "",
        }
    json_cand = txt
    if m_fence := re.search(r"```(?:json)?\s*(\{[\s\S]*?\})\s*```", txt, re.IGNORECASE):
        json_cand = m_fence.group(1).strip()
    elif not json_cand.startswith("{") and "{" in json_cand and "}" in json_cand:
        s_i = json_cand.find("{")
        e_i = json_cand.rfind("}")
        if e_i > s_i:
            json_cand = json_cand[s_i : e_i + 1]
    try:
        obj = json.loads(json_cand)
        if isinstance(obj, dict):
            raw_passed = obj.get("passed")
            passed_ok = raw_passed if isinstance(raw_passed, bool) else False
            raw_risks = obj.get("blind_risks")
            risks = (
                [str(x).strip() for x in raw_risks if str(x).strip()][:4]
                if isinstance(raw_risks, (list, tuple))
                else []
            )
            raw_checks = obj.get("missing_checks")
            checks = (
                [str(x).strip() for x in raw_checks if str(x).strip()][:4]
                if isinstance(raw_checks, (list, tuple))
                else []
            )
            return {
                "passed": passed_ok,
                "blind_risks": risks,
                "missing_checks": checks,
                "simplify_note": str(obj.get("simplify_note") or "").strip()[:240],
                "raw": txt,
            }
    except ValueError:
        pass
    low = txt.lower()
    risks = [ln.lstrip("-* ").strip() for ln in txt.splitlines() if ln.strip().startswith(("-", "*"))][:4]
    neg_pass = bool(re.search(r"\b(?:fail(?:ed)?\s+to\s+pass|did\s+not\s+pass|not\s+passed|bypass(?:ed)?|unverified)\b", low))
    pos_pass = bool(re.search(r"\b(?:passed|pass)\b", low)) and not neg_pass and not risks
    return {
        "passed": pos_pass,
        "blind_risks": risks,
        "missing_checks": [],
        "simplify_note": "",
        "raw": txt,
    }


async def run_goldfish_review(
    *,
    spec_or_goal: str,
    diff_digest: str,
    gates: Sequence[GateSpec] = (),
    client: Any,
    model: str,
    inference_lock: Any = None,
    max_tokens: int = 280,
) -> dict[str, Any]:
    """Run a zero-context blind Goldfish review that triggers `qwen36.c`'s automatic `q36_park`.

    Because this sends ONLY 2 compact messages (~350-550 prompt tok, max `max_tokens` gen tok) with
    `tools=None` and `response_format=GOLDFISH_SCHEMA`, `qwen36.c` automatically parks the warm
    Elephant conversation when the Elephant prompt is >= 1024 tokens and this review fits in `H`.
    Callers should skip automatic reviews when `last_prompt_tokens < 1024` to avoid evicting KV.
    """
    gates_txt = "\n".join(f"- [{g.id}] `{g.cmd}` (expect exit {g.expect_exit})" for g in list(gates)[:12]) or "(none locked)"
    gates_txt = gates_txt[:900]
    user_body = (
        f"GOAL/SPEC:\n{(spec_or_goal or '').strip()[:600]}\n\n"
        f"ACCEPTANCE GATES:\n{gates_txt}\n\n"
        f"DIFF TO REVIEW (blind):\n{(diff_digest or '').strip()[:2200]}\n"
    )
    msgs = [
        {"role": "system", "content": GOLDFISH_SYSTEM_PROMPT},
        {"role": "user", "content": user_body},
    ]
    rf = {
        "type": "json_schema",
        "json_schema": {"name": "goldfish_verdict", "schema": GOLDFISH_SCHEMA},
    }

    async def _call() -> str:
        parts: list[str] = []
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": msgs,
            "thinking_level": "off",
            "tools": None,
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "response_format": rf,
        }
        try:
            stream_ctx = client.stream_chat(**kwargs)
        except TypeError:
            kwargs.pop("response_format", None)
            stream_ctx = client.stream_chat(**kwargs)
        async with contextlib.aclosing(stream_ctx) as stream:
            async for ev in stream:
                if ev.kind == "content" and ev.text:
                    parts.append(ev.text)
        return "".join(parts)

    if inference_lock is not None:
        async with inference_lock:
            raw = await _call()
    else:
        raw = await _call()
    return parse_goldfish_verdict(raw)
