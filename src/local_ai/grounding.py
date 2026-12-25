"""Phase 2 zero-hallucination shield for Baymax.

Includes:
  - Deterministic Claim-to-Evidence Ledger (`audit_claims`) that checks specs,
    versions, units, paths, URLs, and completion claims against *raw* tool outputs
    (including Headroom CCR blobs so compression never hides receipts).
  - Post-action real-world verification contracts (`augment_command_result`) for
    delivery/send commands (`DISPATCH_ONLY`), package installs, services, and rm/mv.
  - Structured Linux sysfs hardware/OS snapshot (`collect_structured_system_info`),
    including `/sys/class/typec/*` so Baymax stops guessing physical port counts.
  - Token entropy / logprob uncertainty analyzer (`compute_token_entropy_summary`)
    compatible with `qwen36.c`'s `DATA ... <lp> <k> [tid tlp]*k` channel.
  - Hot-prefix Devil's Advocate helper (`build_devils_advocate_prompt`).
"""

from __future__ import annotations

import math
import os
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

# --- Claim-to-Evidence Ledger ---

_SPEC_CLAIM_RE = re.compile(
    r"(?<![A-Za-z0-9_.])("
    r"hdmi\s*\d+(?:\.\d+)?|"
    r"usb[-\s]?(?:c|a|4|3\.\d(?:\s*gen\s*\d)?|2\.0)|"
    r"thunderbolt\s*\d|"
    r"sd\s*\d+\.\d|microsd|displayport\s*\d+(?:\.\d+)?|"
    r"\d+(?:\.\d+)?\s*(?:gbps|mbps|gb/s|mb/s|tb/s|mhz|ghz|hz|mah|wh|w|watts|mm|nm|gib|mib|gb|tb|mb)|"
    r"\d+k\s*@\s*\d+\s*hz|"
    r"v\d+\.\d+(?:\.\d+)+"
    r")(?![A-Za-z0-9_])",
    re.IGNORECASE,
)
_COMPLETION_CLAIM_RE = re.compile(
    r"\b("
    r"sent successfully|successfully sent|has been sent|file (?:was )?sent|"
    r"received on|arrived on|successfully delivered|delivered to|"
    r"successfully installed|installed successfully|"
    r"all tests? passed|100%\s+pass"
    r")\b",
    re.IGNORECASE,
)
_NEG_OR_COND_RE = re.compile(
    r"(?:\b(?:not|never|didn't|did\s+not|wasn't|was\s+not|isn't|is\s+not|hasn't|has\s+not|"
    r"haven't|have\s+not|cannot|can't|won't|wouldn't|failed\s+to|if|whether|unless|until|when)\b[^.;\n]{0,24})$",
    re.IGNORECASE,
)
_URL_RE = re.compile(r"https?://[^\s)\]>\"'`]+")
_DISPATCH_CMD_RE = re.compile(
    r"(?:kdeconnect-cli\b.*(?:--share|--send|--ping-msg)|"
    r"(?:dbus-send|gdbus)\b.*(?:shareFile|sendFile|SendFile)|"
    r"\bsendmail\b|\bscp\s+|\bcurl\b.*(?:(?-i:-F\s)|--upload-file))",
    re.IGNORECASE,
)
_INSTALL_FLATPAK_RE = re.compile(r"\bflatpak\s+install\b.*?\s([a-zA-Z0-9_.-]+\.[a-zA-Z0-9_.-]+\.[a-zA-Z0-9_.-]+)")
_UNINSTALL_FLATPAK_RE = re.compile(r"\bflatpak\s+(?:uninstall|remove)\b.*?\s([a-zA-Z0-9_.-]+\.[a-zA-Z0-9_.-]+\.[a-zA-Z0-9_.-]+)")
_SYSTEMCTL_CHANGE_RE = re.compile(
    r"\bsystemctl\s+((?:--[A-Za-z-]+(?:=\S+)?\s+)*)(?:start|stop|restart|reload|enable|disable)\s+"
    r"(?:--[A-Za-z-]+(?:=\S+)?\s+)*([A-Za-z0-9@._-]+)"
)
_POSITIVE_TEST_RE = re.compile(
    r"(?:\b[1-9]\d*\s+passed\b|\ball_checks_passed\b|\bran\s+[1-9]\d*\s+tests?\b.*\bok\b|\bpytest\b.*\bpassed\b)",
    re.IGNORECASE,
)
_POSITIVE_RECEIPT_RE = re.compile(
    r"\b(?:confirmed received|receipt confirmed|delivery confirmed|verified delivered|status[\"']?\s*[:=]\s*[\"']?delivered)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ClaimLedger:
    """Result of auditing a draft answer against raw turn evidence."""

    verified: tuple[str, ...] = ()
    dispatched: tuple[str, ...] = ()
    unbacked: tuple[str, ...] = ()
    saw_scrape_empty: bool = False
    saw_dispatch_only: bool = False
    notes: tuple[str, ...] = field(default_factory=tuple)

    @property
    def has_risk(self) -> bool:
        return bool(self.unbacked or self.dispatched)

    def format_badge(self) -> str:
        parts: list[str] = []
        if self.verified:
            parts.append(f"{len(self.verified)} verified")
        if self.dispatched:
            parts.append(f"{len(self.dispatched)} dispatch-only")
        if self.unbacked:
            preview = ", ".join(self.unbacked[:4])
            more = f" +{len(self.unbacked) - 4}" if len(self.unbacked) > 4 else ""
            parts.append(f"{len(self.unbacked)} unbacked ({preview}{more})")
        if not parts:
            return ""
        return "evidence: " + " · ".join(parts)


def _norm_hay(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").lower())


def _spec_in_hay(spec_key: str, hay_norm: str, hay_compact: str) -> bool:
    pat = re.compile(rf"(?<![a-z0-9.]){re.escape(spec_key)}(?![a-z0-9])")
    if pat.search(hay_norm):
        return True
    compact_key = spec_key.replace(" ", "")
    if compact_key != spec_key:
        cpat = re.compile(rf"(?<![a-z0-9.]){re.escape(compact_key)}(?![a-z0-9])")
        return bool(cpat.search(hay_compact))
    return False


def audit_claims(
    user_prompt: str,
    draft_reply: str,
    tool_outputs: Sequence[tuple[str, bool, str]],
    *,
    raw_blobs: dict[str, str] | None = None,
) -> ClaimLedger:
    """Audit concrete factual and completion claims against raw turn evidence."""
    import json as _json

    reply = (draft_reply or "").strip()
    if not reply or not tool_outputs:
        return ClaimLedger()

    evidence_chunks = [user_prompt or ""]
    tool_only_chunks: list[str] = []
    saw_scrape_empty = False
    saw_dispatch_only = False
    saw_passed_tests = False
    saw_exit0_install = False

    for tname, ok, out in tool_outputs:
        s = out or ""
        evidence_chunks.append(s)
        tool_only_chunks.append(s)
        low = s.lower()
        if "scrape_empty" in low or "scrape_warning" in low or "access denied" in low or '"status_code": 403' in low or '"status":403' in low:
            saw_scrape_empty = True
        if "dispatch_only" in low:
            saw_dispatch_only = True
        if ok and tname == "run_checks":
            try:
                rc_obj = _json.loads(s)
                if isinstance(rc_obj, dict) and rc_obj.get("ok") is True:
                    saw_passed_tests = True
            except ValueError:
                pass
        if ok and tname == "run_command" and re.search(r"^exit_code:\s*0\b", s, re.MULTILINE):
            if _POSITIVE_TEST_RE.search(s) and not re.search(r"\b[1-9]\d*\s+failed\b", low):
                saw_passed_tests = True
            if re.search(r"\[VERIFY_READBACK:\s*flatpak\s+\S+\s*->\s*installed\b", s):
                saw_exit0_install = True

    if raw_blobs:
        evidence_chunks.extend(raw_blobs.values())
        tool_only_chunks.extend(raw_blobs.values())

    hay_norm = _norm_hay("\n".join(evidence_chunks))
    hay_compact = hay_norm.replace(" ", "")
    tool_hay_norm = _norm_hay("\n".join(tool_only_chunks))
    saw_positive_receipt = bool(_POSITIVE_RECEIPT_RE.search(tool_hay_norm))

    verified: list[str] = []
    dispatched: list[str] = []
    unbacked: list[str] = []
    seen_norm: set[str] = set()

    for m in _SPEC_CLAIM_RE.finditer(reply):
        raw_c = m.group(1).strip()
        key = _norm_hay(raw_c)
        if not key or key in seen_norm:
            continue
        seen_norm.add(key)
        if _spec_in_hay(key, hay_norm, hay_compact):
            verified.append(raw_c)
        else:
            unbacked.append(raw_c)

    for m in _COMPLETION_CLAIM_RE.finditer(reply):
        prefix = reply[max(0, m.start() - 40) : m.start()]
        if _NEG_OR_COND_RE.search(prefix):
            continue
        raw_c = m.group(1).strip()
        key = _norm_hay(raw_c)
        if key in seen_norm:
            continue
        seen_norm.add(key)
        if any(w in key for w in ("sent", "received", "arrived", "delivered")):
            if saw_dispatch_only:
                dispatched.append(raw_c)
            elif saw_positive_receipt:
                verified.append(raw_c)
            else:
                unbacked.append(raw_c)
        elif "installed" in key:
            if saw_exit0_install:
                verified.append(raw_c)
            else:
                unbacked.append(raw_c)
        elif "pass" in key:
            if saw_passed_tests:
                verified.append(raw_c)
            else:
                unbacked.append(raw_c)

    for u in _URL_RE.findall(reply):
        clean_u = u.rstrip(".,;:")
        while clean_u.endswith(")") and clean_u.count(")") > clean_u.count("("):
            clean_u = clean_u[:-1]
        if clean_u.lower() not in hay_norm and clean_u.lower() not in seen_norm:
            seen_norm.add(clean_u.lower())
            unbacked.append(clean_u)

    notes: list[str] = []
    if saw_scrape_empty and unbacked:
        notes.append("thin/403 web fetch detected alongside unbacked specs")
    if saw_dispatch_only and dispatched:
        notes.append("delivery command only confirmed local handoff (DISPATCH_ONLY)")

    return ClaimLedger(
        verified=tuple(verified[:16]),
        dispatched=tuple(dispatched[:8]),
        unbacked=tuple(unbacked[:12]),
        saw_scrape_empty=saw_scrape_empty,
        saw_dispatch_only=saw_dispatch_only,
        notes=tuple(notes),
    )


def build_devils_advocate_prompt(ledger: ClaimLedger) -> str:
    """Compact hot-prefix factual correction prompt when Claim Ledger flags risk."""
    bits: list[str] = []
    if ledger.unbacked:
        bits.append("unbacked claims: " + ", ".join(ledger.unbacked[:8]))
    if ledger.dispatched:
        bits.append("dispatch-only claims (unconfirmed delivery): " + ", ".join(ledger.dispatched[:4]))
    if ledger.saw_scrape_empty:
        bits.append("one or more fetched pages returned 403/empty content")
    detail = "; ".join(bits) or "unverified claims"
    return (
        f"[EVIDENCE AUDIT — Do NOT emit `<tool_call>`. Your previous draft contains {detail}. "
        "Write a crisp 2-4 line correction listing ONLY what is literally backed by tool outputs above vs. "
        "what could not be verified on-device/online (never invent specs or claim guaranteed delivery).]"
    )


# --- Post-Action Real-World Verification Contracts ---

def _quick_cmd_text(argv: list[str], timeout_s: float = 4.0) -> str:
    try:
        proc = subprocess.run(argv, capture_output=True, text=True, timeout=timeout_s, check=False)
        out = (proc.stdout or proc.stderr or "").strip()
        return f"rc={proc.returncode} {out[:280]}"
    except (OSError, subprocess.SubprocessError) as exc:
        return f"err={exc}"


def _flatpak_info_readback(app_id: str) -> tuple[bool, str]:
    rb = _quick_cmd_text(["flatpak", "info", app_id])
    if not rb.startswith("rc=0"):
        return False, rb
    m_ver = re.search(r"(?im)^\s*Version:\s*(.+)$", rb)
    ver_note = f"version={m_ver.group(1).strip()}" if m_ver else "ok"
    return True, f"rc=0 {ver_note}"


def augment_command_result(cmd: str, exit_code: int, output: str, *, run_readback: bool = True) -> str:
    """Attach deterministic post-action verification notes to OS/delivery commands."""
    s = output or ""
    c = (cmd or "").strip()
    if not c:
        return s

    tags: list[str] = []
    if exit_code == 0 and _DISPATCH_CMD_RE.search(c):
        tags.append(
            "[DISPATCH_ONLY: exit_code=0 only confirms local handoff/dispatch, NOT recipient receipt. "
            "Do NOT claim guaranteed delivery; ask the user to confirm receipt.]"
        )

    if run_readback and exit_code == 0:
        if m_in := _INSTALL_FLATPAK_RE.search(c):
            app_id = m_in.group(1)
            ok_rb, rb = _flatpak_info_readback(app_id)
            state = "installed" if ok_rb else "NOT found after install"
            if ok_rb:
                tags.append(
                    f"[VERIFY_READBACK: flatpak {app_id} -> {state} ({rb}; "
                    "version already verified — do NOT run `flatpak run ... --version`)]"
                )
            else:
                tags.append(f"[VERIFY_READBACK: flatpak {app_id} -> {state} ({rb})]")
        elif m_un := _UNINSTALL_FLATPAK_RE.search(c):
            app_id = m_un.group(1)
            ok_rb, _rb = _flatpak_info_readback(app_id)
            state = "still present" if ok_rb else "removed"
            tags.append(f"[VERIFY_READBACK: flatpak {app_id} -> {state}]")
        elif m_sc := _SYSTEMCTL_CHANGE_RE.search(c):
            sc_flags = (m_sc.group(1) or "").split()
            unit = m_sc.group(2)
            argv = ["systemctl", "is-active", unit]
            if "--user" in sc_flags:
                argv.insert(1, "--user")
            rb = _quick_cmd_text(argv)
            tags.append(f"[VERIFY_READBACK: systemctl {unit} -> {rb}]")

    if not tags:
        return s
    return s + "\n" + "\n".join(tags)


# --- Structured Hardware / OS Snapshot ---

def _read_first_line(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return ""


def collect_structured_system_info(cwd: Path, *, include_kdeconnect: bool = True) -> str:
    """Compact (~150-token) authoritative Linux sysfs hardware/OS digest."""
    usage = shutil.disk_usage(cwd)
    free_gb = usage.free / 1e9
    total_gb = usage.total / 1e9
    lines: list[str] = []

    vendor = _read_first_line(Path("/sys/class/dmi/id/sys_vendor"))
    pname = _read_first_line(Path("/sys/class/dmi/id/product_name"))
    pver = _read_first_line(Path("/sys/class/dmi/id/product_version"))
    if vendor or pname or pver:
        lines.append(f"device: {' '.join(x for x in (vendor, pname, pver) if x)}")

    import platform as _plat

    lines.append(f"os: {_plat.platform()}")
    de = " / ".join(x for x in (os.environ.get("XDG_CURRENT_DESKTOP"), os.environ.get("XDG_SESSION_TYPE")) if x)
    if de:
        lines.append(f"desktop: {de}")
    lines.append(f"cwd: {cwd}")
    lines.append(f"cpus: {os.cpu_count()} | disk: {free_gb:.1f} GB free / {total_gb:.1f} GB total")

    mem_parts: list[str] = []
    try:
        for ln in Path("/proc/meminfo").read_text().splitlines()[:3]:
            mem_parts.append(ln.strip())
    except OSError:
        pass
    if mem_parts:
        lines.append("mem: " + " | ".join(mem_parts))

    no_turbo = _read_first_line(Path("/sys/devices/system/cpu/intel_pstate/no_turbo"))
    bat_caps = sorted(Path("/sys/class/power_supply").glob("BAT*/capacity"))
    pwr_bits: list[str] = []
    if no_turbo in ("0", "1"):
        pwr_bits.append(f"turbo={'off' if no_turbo == '1' else 'on'}")
    if bat_caps:
        cap = _read_first_line(bat_caps[0])
        stat = _read_first_line(bat_caps[0].parent / "status")
        if cap:
            pwr_bits.append(f"bat={cap}%" + (f" ({stat})" if stat else ""))
    if pwr_bits:
        lines.append("power: " + ", ".join(pwr_bits))

    # Physical USB Type-C ports from Linux UCSI / Type-C class sysfs (ground truth!).
    typec_dir = Path("/sys/class/typec")
    ports = (
        sorted(
            (p for p in typec_dir.glob("port*") if re.fullmatch(r"port\d+", p.name)),
            key=lambda p: int(p.name[4:]),
        )
        if typec_dir.is_dir()
        else []
    )
    if ports:
        p_desc: list[str] = []
        for p in ports:
            prole = _read_first_line(p / "power_role")
            drole = _read_first_line(p / "data_role")
            rev = _read_first_line(p / "usb_typec_revision")
            p_desc.append(f"{p.name}(rev={rev or '?'} power={prole or '?'} data={drole or '?'})")
        lines.append(f"typec_ports ({len(ports)}): " + "; ".join(p_desc))
    else:
        lines.append("typec_ports: not exposed by sysfs")
    lines.append(
        "hardware_note: Linux sysfs cannot reliably count physical USB-A, HDMI, audio, or SD-card chassis slots; "
        "do NOT infer physical port counts from lspci/lsusb hubs alone."
    )

    if include_kdeconnect and shutil.which("kdeconnect-cli"):
        try:
            proc = subprocess.run(
                ["kdeconnect-cli", "-l", "--id-name-only"],
                capture_output=True,
                text=True,
                timeout=1.5,
                check=False,
            )
            devs = [ln.strip() for ln in (proc.stdout or "").splitlines() if ln.strip()] if proc.returncode == 0 else []
            if devs:
                lines.append("kdeconnect: " + "; ".join(devs[:4]))
        except (OSError, subprocess.SubprocessError):
            pass

    return "\n".join(lines)


# --- Logprob / Entropy Uncertainty Radar ---

_FACT_TOK_RE = re.compile(r"\d|[A-Z]{2,}|\.|/|@|v\d")


def compute_token_entropy_summary(tokens: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Compute rolling uncertainty metrics from `qwen36` token logprob frames.

    Each entry expects `{"text": str, "logprob": float, "top_logprobs": list[float]}`.
    """
    if not tokens:
        return {"tokens": 0, "mean_prob": None, "mean_entropy": None, "uncertain_factual_tokens": []}

    probs: list[float] = []
    entropies: list[float] = []
    uncertain_facts: list[dict[str, Any]] = []
    for item in tokens:
        lp = float(item.get("logprob", 0.0))
        txt = str(item.get("text") or "")
        if not math.isfinite(lp):
            continue
        p = max(0.0, min(1.0, math.exp(min(0.0, max(-700.0, lp)))))
        probs.append(p)
        top_lps = [float(x) for x in (item.get("top_logprobs") or []) if isinstance(x, (int, float)) and math.isfinite(float(x))]
        if top_lps:
            m_lp = max(top_lps)
            ps = [math.exp(max(-700.0, x - m_lp)) for x in top_lps]
            s_ps = sum(ps) or 1.0
            ent = -sum((v / s_ps) * math.log(max(1e-12, v / s_ps)) for v in ps)
            entropies.append(ent)
        if p < 0.35 and _FACT_TOK_RE.search(txt.strip()):
            uncertain_facts.append({"text": txt, "prob": round(p, 3), "logprob": round(lp, 3)})

    return {
        "tokens": len(probs),
        "mean_prob": round(sum(probs) / len(probs), 4) if probs else None,
        "mean_entropy": round(sum(entropies) / len(entropies), 4) if entropies else None,
        "uncertain_factual_tokens": uncertain_facts[:16],
    }
