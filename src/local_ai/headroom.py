"""Headroom-At-Ingest: prefix-safe tool output compression + lossless CCR storage.

Unlike retroactive pruning (which mutates older `role='tool'` messages and breaks
Qwen3.6 DeltaNet/KV prefix reuse), every compression happens *before* a tool
result is appended to `self.messages`. Raw unmodified bytes are cached in `kb.db`
(`ccr_blobs`) under `ccr:<hash10>` so both the model (`retrieve_raw`) and the
Claim-to-Evidence Ledger can inspect the full ground-truth output at any time.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any

# Thresholds tuned so small outputs (and exact `read_file` edits) stay untouched.
DEFAULT_MIN_COMPRESS_CHARS = 1200
DEFAULT_TARGET_CHARS = 2400
_EXACT_PRESERVE_TOOLS = frozenset(
    {"read_file", "read_symbol", "write_file", "edit_file", "edit_symbol", "multi_edit", "retrieve_raw", "load_tools"}
)
_IMPORTANT_LOG_RE = re.compile(
    r"(?:exit_code:|error[:\s]|failed|traceback|exception|assertionerror|panic|fatal|warn(?:ing)?[:\s]|"
    r"permission denied|not found|status[\"']?\s*[:=]\s*[45]\d\d|http\s+[45]\d\d|dispatch_only|scrape_empty)",
    re.IGNORECASE,
)
_NOISY_PROGRESS_RE = re.compile(
    r"^(?:\s*[\d.]+\s*%\s*|\s*downloading\b.*|\s*unpacking\b.*|\s*resolving deltas:.*|\s*receiving objects:.*|"
    r"\s*reading package lists.*|\s*[=\-#>]{4,}\s*)$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class HeadroomResult:
    """Result of compressing one tool output at ingest time."""

    text: str
    raw_text: str
    ref_id: str | None
    content_kind: str
    orig_chars: int
    new_chars: int
    compressed: bool

    @property
    def saved_pct(self) -> int:
        if self.orig_chars <= 0 or self.new_chars >= self.orig_chars:
            return 0
        return int(round(100.0 * (self.orig_chars - self.new_chars) / self.orig_chars))


def _crisp_value(val: Any, *, depth: int = 0) -> Any:
    if depth >= 4:
        if isinstance(val, (list, dict)):
            return f"<{type(val).__name__}:{len(val)}>"
        return val
    if isinstance(val, dict):
        out: dict[str, Any] = {}
        for k, v in val.items():
            if v is None or v == "" or v == [] or v == {}:
                continue
            out[k] = _crisp_value(v, depth=depth + 1)
        return out
    if isinstance(val, list):
        if len(val) <= 8:
            return [_crisp_value(x, depth=depth + 1) for x in val]
        head = [_crisp_value(x, depth=depth + 1) for x in val[:5]]
        tail = [_crisp_value(x, depth=depth + 1) for x in val[-2:]]
        return [*head, f"... ({len(val) - 7} items omitted; total={len(val)}) ...", *tail]
    if isinstance(val, str) and len(val) > 480:
        return val[:380] + f" ... (+{len(val) - 380} chars)"
    return val


def _smart_crush_json(raw: str, target_chars: int) -> str | None:
    try:
        data = json.loads(raw)
    except ValueError:
        return None
    if not isinstance(data, (dict, list)):
        return None
    crushed = _crisp_value(data)
    text = json.dumps(crushed, ensure_ascii=False, separators=(",", ":"))
    if len(text) <= target_chars:
        return text
    # Second pass: keep more compact structure when still bulky.
    if isinstance(crushed, dict):
        compact: dict[str, Any] = {}
        for k, v in crushed.items():
            if isinstance(v, str) and len(v) > 220:
                compact[k] = v[:180] + f"...(+{len(v) - 180})"
            elif isinstance(v, list) and len(v) > 5 and not any(
                isinstance(x, str) and "items omitted; total=" in x for x in v
            ):
                compact[k] = [*v[:3], f"...({len(v) - 4} omitted; total={len(v)})...", v[-1]]
            else:
                compact[k] = v
        text = json.dumps(compact, ensure_ascii=False, separators=(",", ":"))
    return text if len(text) < len(raw) else None


def _compress_logs(raw: str, target_chars: int) -> str:
    lines = raw.splitlines()
    if not lines:
        return raw
    # Always preserve head (exit_code + banner), important diagnostics, and tail.
    keep_idx: set[int] = set()
    for i in range(min(4, len(lines))):
        keep_idx.add(i)
    for i in range(max(0, len(lines) - 24), len(lines)):
        keep_idx.add(i)
    for i, ln in enumerate(lines):
        if _IMPORTANT_LOG_RE.search(ln):
            keep_idx.add(i)

    # Collapse repeated normalized lines and progress bar spam outside kept anchors.
    out: list[str] = []
    seen_norm: Counter[str] = Counter()
    skipped_run = 0
    for i, ln in enumerate(lines):
        compact_ln = re.sub(r"[ \t]{2,}", " ", ln.rstrip())
        norm_raw = re.sub(r"\d+", "#", compact_ln.strip())
        norm = hashlib.sha1(norm_raw.encode("utf-8", errors="replace")).hexdigest()[:16] if norm_raw else ""
        is_prog = bool(_NOISY_PROGRESS_RE.match(ln))
        is_dup = bool(norm) and seen_norm[norm] >= 2 and i not in keep_idx
        if i in keep_idx or (not is_prog and not is_dup):
            if skipped_run > 0:
                out.append(f"... [{skipped_run} repetitive/progress lines collapsed]")
                skipped_run = 0
            out.append(compact_ln)
            if norm:
                seen_norm[norm] += 1
        else:
            skipped_run += 1
    if skipped_run > 0:
        out.append(f"... [{skipped_run} repetitive/progress lines collapsed]")

    joined = "\n".join(out)
    if len(joined) <= target_chars:
        return joined

    # Final bounded budget: keep top head + important matches + tail without overlap or mid-line cuts.
    head_n = min(10, max(1, len(out) // 3))
    tail_n = min(12, max(0, len(out) - head_n))
    head = out[:head_n]
    tail = out[len(out) - tail_n :] if tail_n else []
    mid_slice = out[head_n : len(out) - tail_n] if tail_n else out[head_n:]
    mid_imp = [ln for ln in mid_slice if _IMPORTANT_LOG_RE.search(ln)]
    while tail and sum(len(x) + 1 for x in head + tail) + 120 > target_chars:
        if len(tail) > 4:
            tail.pop(0)
        elif len(head) > 4:
            head.pop()
        else:
            break
    mid_budget = max(0, target_chars - sum(len(x) + 1 for x in head + tail) - 120)
    picked_mid: list[str] = []
    used = 0
    for ln in mid_imp:
        if used + len(ln) + 1 > mid_budget:
            break
        picked_mid.append(ln)
        used += len(ln) + 1
    parts = [*head]
    omitted = max(0, len(out) - len(head) - len(tail) - len(picked_mid))
    if omitted:
        parts.append(f"... [{omitted} lines elided; filter via kb_search(query=..., ref_id=...)]")
    parts.extend(picked_mid)
    if omitted and picked_mid:
        parts.append("... [tail follows]")
    parts.extend(tail)
    # Enforce target_chars on whole-line boundaries.
    fitted: list[str] = []
    total_len = 0
    for ln in parts:
        extra = len(ln) + (1 if fitted else 0)
        if fitted and total_len + extra > target_chars:
            break
        fitted.append(ln)
        total_len += extra
    res = "\n".join(fitted)
    return res if len(res) <= target_chars else res[:target_chars]


def _compress_generic_text(raw: str, target_chars: int) -> str:
    head_n = int(target_chars * 0.55)
    tail_n = max(400, target_chars - head_n - 80)
    omitted = max(0, len(raw) - head_n - tail_n)
    return f"{raw[:head_n].rstrip()}\n... [{omitted} chars elided; inspect via retrieve_raw] ...\n{raw[-tail_n:].lstrip()}"


def detect_content_kind(tool_name: str, raw: str) -> str:
    s = (raw or "").lstrip()
    if tool_name in ("web_search", "web_research", "fetch_url", "http_api", "hf_hub"):
        return "json" if re.match(r"^(?:\{|\[[\s\"{\[\d\-tfn])", s) else "web"
    if re.match(r"^(?:\{|\[[\s\"{\[\d\-tfn])", s):
        return "json"
    if tool_name in ("run_command", "system_logs", "run_checks", "job_status", "workload_run") or s.startswith("exit_code:"):
        return "log"
    if tool_name in ("search_files", "find_references", "list_dir", "kb_search", "repo_map"):
        return "log"
    return "text"


def compress_tool_output(
    tool_name: str,
    raw_text: str,
    *,
    kb: Any = None,
    min_chars: int = DEFAULT_MIN_COMPRESS_CHARS,
    target_chars: int = DEFAULT_TARGET_CHARS,
) -> HeadroomResult:
    """Route and compress one tool output *before* inserting it into `self.messages`."""
    raw = raw_text or ""
    orig_n = len(raw)
    if orig_n <= min_chars or tool_name in _EXACT_PRESERVE_TOOLS or "\n[headroom:" in raw[-280:]:
        return HeadroomResult(raw, raw, None, "raw", orig_n, orig_n, False)

    kind = detect_content_kind(tool_name, raw)
    candidate: str | None = None
    if kind == "json":
        candidate = _smart_crush_json(raw, target_chars)
    if candidate is None and kind in ("log", "web"):
        candidate = _compress_logs(raw, target_chars)
    if candidate is None:
        candidate = _compress_generic_text(raw, target_chars)

    # Require meaningful savings (>= 15% and >= 200 chars) before paying footer overhead.
    if len(candidate) + 140 >= orig_n or (orig_n - len(candidate)) < max(200, int(orig_n * 0.15)):
        return HeadroomResult(raw, raw, None, kind, orig_n, orig_n, False)

    digest = hashlib.sha256(raw.encode("utf-8", errors="replace")).hexdigest()
    ref_id: str | None = None
    if kb is not None and hasattr(kb, "put_ccr_blob"):
        cand_ref = f"ccr:{digest[:10]}"
        try:
            stored = kb.put_ccr_blob(cand_ref, tool_name, raw, digest)
            ref_id = str(stored) if stored else cand_ref
        except Exception:
            ref_id = None

    if ref_id:
        footer_tmpl = (
            f"\n[headroom:{kind} {orig_n}->{{new_n}} chars ({{pct}}% saved) | "
            f"raw={ref_id} — filter via kb_search(query=\"...\", ref_id=\"{ref_id}\")]"
        )
    else:
        footer_tmpl = f"\n[headroom:{kind} {orig_n}->{{new_n}} chars ({{pct}}% saved)]"
    est_total = len(candidate) + len(footer_tmpl.format(new_n=len(candidate), pct=0))
    saved_pct = max(0, int(round(100.0 * (orig_n - est_total) / orig_n)))
    footer = footer_tmpl.format(new_n=est_total, pct=saved_pct)
    final_txt = candidate + footer
    return HeadroomResult(final_txt, raw, ref_id, kind, orig_n, len(final_txt), True)
