"""Async HTTP/SSE client for baymax_engine's OpenAI-compatible gateway."""

from __future__ import annotations

import ast
import asyncio
import contextlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, AsyncIterator

import httpx

THINKING_LEVELS: tuple[str, ...] = ("off", "low", "medium", "high", "xhigh")
APP_THINKING_MODES: tuple[str, ...] = ("off", "auto", "smart-high", "low", "medium", "high", "xhigh")
PLAN_MODES: tuple[str, ...] = ("auto", "on", "off")

_DEEP_THINK_RE = re.compile(
    r"\b(architect|architecture|optimi[sz]e|benchmark|debug|traceback|segfault|"
    r"race condition|deadlock|refactor|analyze|compare|trade[- ]?off|design|"
    r"algorithm|theorem|prove|proof|memory leak|profile|bottleneck)\b",
    re.IGNORECASE,
)
_CODE_THINK_RE = re.compile(
    r"\b(write|edit|implement|fix|patch|create|update|build|compile|test|pytest|"
    r"function|class|script|module|diff|bug|error|install|configure)\b",
    re.IGNORECASE,
)
_PLAN_TASK_RE = re.compile(
    r"\b(audit|refactor|implement|benchmark|build|design|investigate|debug|add\s+a|compare|workflow|step[- ]by[- ]step)\b",
    re.IGNORECASE,
)
_HUGE_PROJECT_RE = re.compile(
    r"\b(project|architecture|architect|from scratch|entire|full[- ]?stack|application|android app|system design|roadmap|redesign|build a|create an? (?:app|engine|framework|tool|service))\b",
    re.IGNORECASE,
)
_AUTONOMY_DIRECTIVE_RE = re.compile(
    r"\b(autonomously|autonmously|do everything|don'?t wait|dont wait|cut no corners|"
    r"(?:gonna|going to) sleep|take all (?:the )?decisions|all (?:the )?p?permissions|"
    r"without (?:my )?(?:permission|asking|reply)|on your own|all (?:on|up ?to) you|"
    r"do it all|just make it|end to end|keep going|don'?t ask|dont ask)\b",
    re.IGNORECASE,
)
_ACTION_BUILD_RE = re.compile(
    r"\b(initiali[sz]e|scaffold|implement|build|create|write|generate|compile|install|download|set ?up|make)\b",
    re.IGNORECASE,
)
_PLAN_DISCUSS_RE = re.compile(
    r"\b(planning to (?:make|build|create|write|design|develop)|"
    r"i was (?:actually )?planning|thinking (?:of|about) (?:making|building|creating)|"
    r"recommend|which language|what (?:language|stack|framework)|what do you think|"
    r"should (?:i|we) use|how should (?:i|we)|let'?s plan|help me plan|plan first|"
    r"before (?:writing|building|coding)|may i tell|pros and cons|proposal|implementation plan)\b",
    re.IGNORECASE,
)
_EXPLICIT_EXEC_RE = re.compile(
    r"\b(go ahead|start (?:building|writing|scaffolding|coding)|build it now|write it now|"
    r"yes[,]? (?:build|do|start|go|proceed|implement)|looks good[,]? (?:go|build|start|proceed)|"
    r"proceed with (?:the )?(?:plan|build)|run all (?:the )?commands)\b",
    re.IGNORECASE,
)


_PATH_TOKEN_RE = re.compile(r"(?:/|~/)[^\s]+")


def _strip_paths(text: str) -> str:
    return _PATH_TOKEN_RE.sub(" ", text or "")


def is_autonomous_request(text: str) -> bool:
    """Return True when the user explicitly requests continuous autonomous execution."""
    clean = _strip_paths(_RUNTIME_HEADER_RE.sub("", text or "")).strip()
    return bool(clean and _AUTONOMY_DIRECTIVE_RE.search(clean))


def is_planning_discussion_request(text: str) -> bool:
    """Return True when the user is planning, exploring, or asking for recommendations (not approving writes)."""
    clean = _strip_paths(_RUNTIME_HEADER_RE.sub("", text or "")).strip()
    if not clean or _PURE_GREETING_RE.match(clean):
        return False
    if _AUTONOMY_DIRECTIVE_RE.search(clean) or _EXPLICIT_EXEC_RE.search(clean):
        return False
    return bool(_PLAN_DISCUSS_RE.search(clean))


def is_huge_project_request(text: str) -> bool:
    """Return True when the request describes a multi-file/end-to-end project build."""
    clean = _strip_paths(_RUNTIME_HEADER_RE.sub("", text or "")).strip()
    return bool(clean and _HUGE_PROJECT_RE.search(clean))


def is_action_build_request(text: str) -> bool:
    """Return True when the user expects concrete file/command execution, not a prose-only summary."""
    clean = _strip_paths(_RUNTIME_HEADER_RE.sub("", text or "")).strip()
    if not clean or _PURE_GREETING_RE.match(clean):
        return False
    if is_planning_discussion_request(clean):
        return False
    low = clean.lower()
    if re.search(r"\b(explain|what is|how does)\b", low) and not _AUTONOMY_DIRECTIVE_RE.search(clean):
        return False
    return bool(_AUTONOMY_DIRECTIVE_RE.search(clean) or (_ACTION_BUILD_RE.search(clean) and re.search(r"\b(project|app|codebase|file|files|gradle|apk|script|module|directory|folder|run all)\b", low)))
_PURE_GREETING_RE = re.compile(
    r"^(hi|hello|hey|yo|sup|good morning|good evening|thanks|thank you|ok|okay|nice|cool|bye)[!.,\s?]*$",
    re.IGNORECASE,
)
_SIMPLE_CMD_RE = re.compile(
    r"^(who is|when was|where is|what time|define|list|show|print|status)\b",
    re.IGNORECASE,
)
_ANALYTICAL_SHORT_RE = re.compile(
    r"\b(why|how|explain|difference|compare|reason|fail|failing|broken|bug|error|slow|fast|recommend|should|which)\b",
    re.IGNORECASE,
)
_RESEARCH_THINK_RE = re.compile(
    r"\b(latest|newest|current|recent|models?|search|web|internet|huggingface|github|news|today|2026|what are|tell me)\b",
    re.IGNORECASE,
)
_STALE_CUTOFF_RE = re.compile(
    r"\b(knowledge cutoff|don't have real-time|do not have real-time|no internet access|"
    r"cannot access (?:the )?(?:web|internet)|cannot browse|haven't been released|"
    r"as of my (?:last )?(?:update|cutoff)|as of (?:january|february|march|april|may|june|july|august|september|october) 202[0-6])\b",
    re.IGNORECASE,
)
_LIVE_FACT_RE = re.compile(
    r"\b(latest|newest|current|currently|recent|recently|today|now|this week|this month|"
    r"2026|what happened|who is the (?:current )?(?:ceo|president|pm|prime minister)|"
    r"stock price|exchange rate|weather|release date|trending|huggingface|benchmarks?)\b",
    re.IGNORECASE,
)
_STALE_VERSION_RE = re.compile(
    r"\b(qwen\s*3\.5|qwen\s*3\.6|qwen\s*3\.8|qwen\s*3\b|qwen\s*2\.5|qwen\s*2\b|"
    r"gemma\s*[23]\b|llama\s*3\.3|llama\s*3\b|deepseek[- ]v3|claude\s*3\.7|gpt-4o)\b",
    re.IGNORECASE,
)
_HEDGING_RE = re.compile(
    r"\b(i think|might be|probably|not completely sure|as far as i know|if i recall|unclear whether)\b",
    re.IGNORECASE,
)
_INCOMPLETE_WEB_RE = re.compile(
    r"\b(web lookup limit|couldn't verify|could not verify|could not confirm|unable to verify|unclear from|may have missed|haven't confirmed|"
    r"can't definitively|cannot definitively|earlier answer was wrong|you're right to call|limitation of my)\b",
    re.IGNORECASE,
)
_BLOCKED_PAGE_RE = re.compile(
    r"\b(access denied|403 forbidden|just a moment|cloudflare|enable javascript|captcha|permission to access)\b",
    re.IGNORECASE,
)
_CHASSIS_SPEC_QUERY_RE = re.compile(
    r"\b(ports?|usb[- ]?[ac]|type[- ]?c|thunderbolt|hdmi|wattage|nits|refresh rate|battery wh|ram slots?)\b",
    re.IGNORECASE,
)
_CHASSIS_SPEC_CLAIM_RE = re.compile(
    r"\b(usb[- ]?a|type[- ]?c|usb[- ]?c|hdmi\s*[12]\.|thunderbolt\s*\d|tb4|dedicated power[- ]only|charging only|total physical ports)\b",
    re.IGNORECASE,
)
_DISPUTE_QUERY_RE = re.compile(
    r"\b(how the hell|wrong|hallucinat|actually there are|incorrect|lied|why did you say)\b",
    re.IGNORECASE,
)
_TRUNCATED_TAIL_OK = frozenset(".!?`\"')]}0123456789*")
_DANGLING_TOOL_TAG_RE = re.compile(r"<tool_call\b.*$|</?tool_call\b[^>]*>", re.DOTALL | re.IGNORECASE)
CONFIDENCE_TARGET = 0.98
_TRAILING_COMMA_RE = re.compile(r",\s*([}\]])")
_XML_TOOL_BLOCK_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL | re.IGNORECASE)
_XML_ARG_PAIR_RE = re.compile(
    r"<arg_key>\s*(.*?)\s*</arg_key>\s*<arg_value>\s*(.*?)\s*</arg_value>",
    re.DOTALL | re.IGNORECASE,
)
_XML_PARAM_RE = re.compile(
    r"<parameter=([^>\s]+)>\s*(.*?)\s*</parameter>",
    re.DOTALL | re.IGNORECASE,
)


_RUNTIME_HEADER_RE = re.compile(r"^(?:\[(?:cwd:|today:|memory:)[^\n]*\]\s*\n?)+", re.IGNORECASE)


def is_stale_cutoff_reply(user_text: str, reply_text: str) -> bool:
    """Detect when the model excuses pre-cutoff knowledge instead of verifying live web tools."""
    clean_u = _RUNTIME_HEADER_RE.sub("", user_text or "").strip()
    if not clean_u or not reply_text:
        return False
    if not (_RESEARCH_THINK_RE.search(clean_u) or _ANALYTICAL_SHORT_RE.search(clean_u)):
        return False
    return bool(_STALE_CUTOFF_RE.search(reply_text))


@dataclass(frozen=True)
class ConfidenceAssessment:
    """Confidence audit over Option B gate, tool evidence, and generated draft."""

    score: float
    action: str  # "accept" | "force_web_verify" | "retry_search_query" | "deepen_evidence"
    reason: str
    suggested_category: str = "auto"


def _extract_web_evidence_stats(outputs: list[tuple[str, bool, str]]) -> dict[str, Any]:
    """Summarize usable web blobs, deep page reads, unique URLs, and independent domains (ignoring 403/thin blurbs)."""
    blobs: list[str] = []
    used_search = False
    used_fetch = False
    used_research = False
    failed_fetches = 0
    usable_fetches = 0
    urls: set[str] = set()
    domains: set[str] = set()

    for name, ok, out in outputs:
        if name not in ("web_search", "web_research", "fetch_url"):
            continue
        txt = (out or "").strip()
        if not ok or not txt:
            if name == "fetch_url":
                failed_fetches += 1
            continue

        try:
            payload = json.loads(txt)
        except ValueError:
            payload = None

        if name == "fetch_url" and isinstance(payload, dict):
            status = int(payload.get("status") or payload.get("status_code") or 200)
            body_txt = str(payload.get("content") or payload.get("excerpt") or "").strip()
            title_txt = str(payload.get("title") or "").strip()
            has_structured = bool(payload.get("headings") or payload.get("code_blocks") or payload.get("json_data"))
            if status >= 400 or payload.get("error") or _BLOCKED_PAGE_RE.search(f"{title_txt}\n{body_txt[:300]}"):
                failed_fetches += 1
                continue
            if len(body_txt) < 45 and not has_structured:
                failed_fetches += 1
                continue
            usable_fetches += 1
            used_fetch = True
        elif name == "web_search":
            used_search = True
        elif name == "web_research":
            used_research = True

        blobs.append(txt)
        items: list[dict[str, Any]] = []
        if isinstance(payload, dict):
            items.append(payload)
            for key in ("results", "sources"):
                sub = payload.get(key)
                if isinstance(sub, list):
                    for it in sub:
                        if isinstance(it, dict):
                            it_body = str(it.get("content") or it.get("excerpt") or "")
                            it_title = str(it.get("title") or "")
                            if not _BLOCKED_PAGE_RE.search(f"{it_title}\n{it_body[:250]}"):
                                items.append(it)
        elif isinstance(payload, list):
            items.extend(it for it in payload if isinstance(it, dict))

        for it in items:
            u = str(it.get("url") or "").strip().rstrip("/")
            if u.startswith(("http://", "https://", "ref:web:")):
                urls.add(u)
                dom = str(it.get("domain") or "").strip().lower()
                if not dom:
                    m_dom = re.match(r"https?://(?:www\.)?([^/:?#]+)", u, re.IGNORECASE)
                    dom = m_dom.group(1).lower() if m_dom else ""
                if dom:
                    domains.add(dom)
            elif dom := str(it.get("domain") or "").strip().lower():
                domains.add(dom)

        for raw_u in re.findall(r"https?://[^\s\"'<>\\]+", txt):
            clean_u = raw_u.rstrip(".,;:)]}")
            if "edgesuite.net" in clean_u.lower():
                continue
            urls.add(clean_u)
            if m_dom := re.match(r"https?://(?:www\.)?([^/:?#]+)", clean_u, re.IGNORECASE):
                domains.add(m_dom.group(1).lower())

    return {
        "blobs": blobs,
        "used_search": used_search,
        "used_fetch": used_fetch,
        "used_research": used_research,
        "used_deep_read": used_fetch or used_research,
        "failed_fetches": failed_fetches,
        "usable_fetches": usable_fetches,
        "unique_urls": urls,
        "unique_domains": domains,
        "joined": "\n".join(blobs).lower(),
    }


def has_sufficient_web_evidence(outputs: list[tuple[str, bool, str]]) -> bool:
    """Return True when gathered web sources already meet cross-domain grounding thresholds."""
    ev = _extract_web_evidence_stats(outputs)
    return bool(
        len(ev["unique_domains"]) >= 2
        and len(ev["unique_urls"]) >= 3
        and (ev["used_deep_read"] or len(ev["unique_domains"]) >= 3)
    )


def should_buffer_for_confidence(user_text: str, gate: dict[str, Any] | None = None) -> bool:
    """Buffer prose briefly when live web verification may be required."""
    clean_u = _RUNTIME_HEADER_RE.sub("", user_text or "").strip()
    if not clean_u or _PURE_GREETING_RE.match(clean_u):
        return False
    answers = (gate or {}).get("answers") or {}
    lane = answers.get("route_lane") or {}
    if (gate or {}).get("head_loaded") and (
        lane.get("choice") == "web_live"
        or "web_live" in (lane.get("prediction_set") or ())
    ):
        return True
    return bool(_LIVE_FACT_RE.search(clean_u))


def assess_turn_confidence(
    user_text: str,
    reply_text: str,
    *,
    gate: dict[str, Any] | None = None,
    tool_outputs: list[tuple[str, bool, str]] | None = None,
    web_used: int = 0,
    edited_files: list[str] | None = None,
    passed_check_cmd: str | None = None,
    workspace_root: Path | None = None,
) -> ConfidenceAssessment:
    """Audit whether the model's action/reply reaches >=98% grounded confidence or needs web/code verification."""
    clean_u = _RUNTIME_HEADER_RE.sub("", user_text or "").strip()
    answers = (gate or {}).get("answers") or {}
    lane = answers.get("route_lane") or {}
    cat_ans = answers.get("web_cat") or {}
    gate_loaded = bool((gate or {}).get("head_loaded"))
    gate_web = gate_loaded and (
        lane.get("choice") == "web_live"
        or (lane.get("abstain") and "web_live" in (lane.get("prediction_set") or ()))
    )
    suggested_cat = str(cat_ans.get("choice") or "auto") if cat_ans.get("route") == "auto" else "auto"
    if suggested_cat not in ("models", "code", "news", "docs", "general", "auto"):
        suggested_cat = "auto"
    if suggested_cat == "auto" and re.search(r"\b(qwen|llama|deepseek|gemma|mistral|model|models|gguf|weights)\b", clean_u, re.IGNORECASE):
        suggested_cat = "models"

    outputs = list(tool_outputs or [])
    code_edits = [
        f
        for f in (edited_files or [])
        if Path(f).suffix.lower() in {".py", ".c", ".h", ".cpp", ".hpp", ".rs", ".ts", ".tsx", ".js", ".jsx", ".go", ".sh"}
    ]
    if code_edits and passed_check_cmd is None:
        return ConfidenceAssessment(
            score=0.62,
            action="verify_code",
            reason=f"edited {len(code_edits)} code file(s) without running checks/tests",
            suggested_category="code",
        )

    if workspace_root is not None and (outputs or code_edits) and web_used == 0 and reply_text:
        seen_blob = "\n".join(str(out or "") for _n, _ok, out in outputs)
        for cand in re.findall(r"`((?:src|tests|colibri)/[A-Za-z0-9_./-]+\.[A-Za-z0-9]{1,8})`", reply_text):
            if cand in clean_u or cand in seen_blob:
                continue
            if not (workspace_root / cand).exists():
                return ConfidenceAssessment(
                    score=0.58,
                    action="verify_code",
                    reason=f"cited unverified path `{cand}`",
                    suggested_category="code",
                )

    stripped_reply = (reply_text or "").strip()
    tail_char = stripped_reply[-1] if stripped_reply else ""
    is_truncated_reply = bool(
        len(stripped_reply) > 40
        and tail_char not in _TRUNCATED_TAIL_OK
        and (tail_char.isalnum() or tail_char in ",;:-([{")
        and not stripped_reply.endswith("---")
    )

    has_local_tools = any(name not in ("web_search", "web_research", "fetch_url") and ok for name, ok, _ in outputs)
    if web_used == 0:
        # Hardware spec queries (USB-A count, HDMI version, chassis ports) cannot be proven by lspci/lsusb alone.
        unverified_chassis_claim = bool(
            has_local_tools
            and _CHASSIS_SPEC_QUERY_RE.search(clean_u)
            and _CHASSIS_SPEC_CLAIM_RE.search(stripped_reply)
            and not _INCOMPLETE_WEB_RE.search(stripped_reply)
        )
        if unverified_chassis_claim:
            joined_local = "\n".join(str(out or "").lower() for _n, _ok, out in outputs)
            if "usb-a" not in joined_local and "hdmi 2." not in joined_local and "hdmi 1." not in joined_local:
                return ConfidenceAssessment(
                    score=0.58,
                    action="force_web_verify",
                    reason="chassis physical port counts/versions unverified from bus scan alone",
                    suggested_category="general",
                )

        want_live = (bool(_LIVE_FACT_RE.search(clean_u)) or bool(gate_web)) and not has_local_tools
        has_live_url = "http://" in reply_text or "https://" in reply_text

        if not want_live:
            if is_stale_cutoff_reply(clean_u, reply_text):
                return ConfidenceAssessment(
                    score=0.35,
                    action="force_web_verify",
                    reason="cutoff excuse",
                    suggested_category=suggested_cat,
                )
            base = 0.99 if (gate_loaded and lane.get("route") == "auto" and float(lane.get("confidence") or 0.0) >= 0.85) else 0.98
            if is_truncated_reply:
                base = min(base, 0.72)
            elif _DISPUTE_QUERY_RE.search(clean_u) or _INCOMPLETE_WEB_RE.search(stripped_reply) or _HEDGING_RE.search(stripped_reply):
                base = min(base, 0.82)
            return ConfidenceAssessment(
                score=base,
                action="accept",
                reason="confident" if base >= 0.90 else "honest uncertainty or truncated draft",
                suggested_category=suggested_cat,
            )

        score = 0.92
        reasons: list[str] = []
        if is_stale_cutoff_reply(clean_u, reply_text):
            score -= 0.65
            reasons.append("cutoff excuse")
        if _STALE_VERSION_RE.search(reply_text) and not has_live_url:
            score -= 0.60
            reasons.append("stale model/version claim without live web check")
        if gate_web and not has_live_url:
            score -= 0.45
            reasons.append("gate=web_live without tool lookup")
        if _HEDGING_RE.search(reply_text) and not has_live_url:
            score -= 0.35
            reasons.append("hedging on live query")
        if not has_live_url:
            score -= 0.30
            reasons.append("unverified live query")

        if score < 0.65:
            return ConfidenceAssessment(
                score=max(0.15, round(score, 2)),
                action="force_web_verify",
                reason=", ".join(dict.fromkeys(reasons)) or "unverified time-sensitive claim",
                suggested_category=suggested_cat,
            )
        return ConfidenceAssessment(
            score=min(0.99, round(max(score, 0.98 if has_live_url else score), 2)),
            action="accept",
            reason="confident",
            suggested_category=suggested_cat,
        )

    # Web tools ran: inspect fetched evidence depth, cross-domain diversity, and topic grounding.
    ev = _extract_web_evidence_stats(outputs)
    joined = ev["joined"]
    if not ev["blobs"] or ('"succeeded":0' in joined and '"results":[]' in joined):
        return ConfidenceAssessment(
            score=0.35,
            action="retry_search_query",
            reason="web tools returned no usable sources",
            suggested_category=suggested_cat,
        )

    # Empty or aborted draft (e.g. stripped dangling <tool_call> after thinking) -> synthesize directly, don't loop search.
    if len((reply_text or "").strip()) < 20:
        return ConfidenceAssessment(
            score=0.72,
            action="synthesize_direct",
            reason="empty draft after web lookups; write final answer",
            suggested_category=suggested_cat,
        )

    had_sparse_empty = any(
        name in ("web_search", "web_research") and ok and ('"count":0' in txt.replace(" ", "") or '"count": 0' in txt)
        for name, ok, txt in outputs
    )
    _STOP_CONCRETE = frozenset(
        {
            "what", "when", "where", "which", "whom", "whose", "why", "how", "are", "was", "were",
            "the", "and", "for", "with", "from", "into", "onto", "about", "that", "this", "these",
            "those", "there", "their", "they", "them", "your", "have", "has", "had", "been", "will",
            "would", "could", "should", "can", "just", "like", "very", "much", "more", "most", "some",
            "only", "also", "then", "than", "best", "good", "make", "work", "used", "using", "need",
            "want", "give", "tell", "show", "find", "check", "latest", "newest", "current", "today",
            "recent", "released", "release", "date", "time", "many", "hey", "mate", "please", "models",
            "model", "small", "tiny", "around", "laptop", "device", "machine", "system", "specs",
            "details", "specifications", "information", "things", "thing", "own",
        }
    )
    u_terms = [
        t.lower()
        for t in re.findall(r"[A-Za-z0-9_+.-]{3,}", clean_u.replace("-", " "))
        if t.lower() not in _STOP_CONCRETE
    ]
    matched_terms = sum(1 for t in u_terms if (t in joined or (t.endswith("s") and len(t) > 3 and t[:-1] in joined))) if u_terms else 0
    needed_terms = 1 if len(u_terms) <= 2 else max(1, len(u_terms) // 2)
    # Only skip strict entity-ratio gating when an earlier narrow search returned 0 hits and we fell back cleanly.
    if u_terms and matched_terms < needed_terms and not (had_sparse_empty and web_used >= 2 and ev["unique_urls"]):
        return ConfidenceAssessment(
            score=0.45,
            action="retry_search_query",
            reason=f"web results missed key topic entities ({matched_terms}/{len(u_terms)} matched)",
            suggested_category=suggested_cat,
        )

    n_urls = len(ev["unique_urls"])
    n_doms = len(ev["unique_domains"])
    used_deep = bool(ev["used_deep_read"])
    used_research = bool(ev["used_research"])
    used_fetch = bool(ev["used_fetch"])

    score = 0.85
    if used_research or (used_fetch and n_urls >= 2):
        score += 0.05
    elif used_fetch:
        score += 0.03
    elif web_used >= 3 and n_doms >= 3 and n_urls >= 5:
        # Broad multi-round corroboration across >=3 domains suffices when deep page fetch isn't needed.
        score += 0.05
    elif web_used >= 2 and had_sparse_empty and len(stripped_reply) >= 120:
        # Online search returned empty on narrow sub-queries (hard/novel premise); accept honest synthesis.
        score += 0.05

    if n_urls >= 2 or len(ev["blobs"]) >= 2 or used_research:
        score += 0.04
    if n_doms >= 2 or used_research:
        score += 0.04
    if used_deep and n_urls >= 4 and n_doms >= 2:
        score += 0.01

    if ev.get("failed_fetches", 0) > 0 and ev.get("usable_fetches", 0) == 0 and not used_research:
        score = min(score, 0.72)

    reply_uncertain = bool(
        _HEDGING_RE.search(reply_text)
        or _INCOMPLETE_WEB_RE.search(reply_text)
        or is_stale_cutoff_reply(clean_u, reply_text)
    )
    if reply_uncertain:
        score = min(score - 0.08, 0.91)
    if is_truncated_reply:
        score = min(score, 0.72)

    score = round(max(0.35, min(0.99, score)), 2)
    if score >= CONFIDENCE_TARGET:
        return ConfidenceAssessment(
            score=score,
            action="accept",
            reason="verified >=98% across primary web evidence",
            suggested_category=suggested_cat,
        )

    if not used_deep:
        gap = "snippet-only results; read primary page(s) via fetch_url or web_research"
    elif n_doms < 2:
        gap = "single-domain evidence only; verify with a second independent source"
    elif reply_uncertain:
        gap = "draft shows uncertainty; run targeted follow-up lookup to confirm"
    else:
        gap = "need additional primary sources before finalizing"
    return ConfidenceAssessment(
        score=score,
        action="deepen_evidence",
        reason=gap,
        suggested_category=suggested_cat,
    )


def _msg_plain_text(msg: dict[str, Any]) -> str:
    raw = msg.get("content")
    if isinstance(raw, list):
        return " ".join(str(p.get("text", "")) for p in raw if isinstance(p, dict)).strip()
    return str(raw or "").strip()


def classify_turn_thinking(
    messages: list[dict[str, Any]],
    *,
    step: int = 0,
) -> tuple[str, int | None]:
    """Choose `(wire_reasoning_effort, soft_think_char_budget)` automatically for `auto` mode."""
    last_user = ""
    recent_tools: list[str] = []
    for m in reversed(messages):
        role = m.get("role")
        if role == "tool" and not last_user:
            recent_tools.append(_msg_plain_text(m))
        elif role == "user":
            last_user = _RUNTIME_HEADER_RE.sub("", _msg_plain_text(m)).strip()
            break

    if recent_tools:
        joined = "\n".join(recent_tools).lower()
        has_err = any(k in joined for k in ("traceback", "error:", "failed", "exception", "exit_code: 1", "exit_code: 2"))
        if has_err:
            return "medium", 4200
        is_web_bundle = '"today"' in joined and ('"sources"' in joined or '"results"' in joined or '"url"' in joined)
        if is_web_bundle or _DEEP_THINK_RE.search(last_user) or _RESEARCH_THINK_RE.search(last_user):
            return "low", 2400
        if step > 0:
            return "off", None

    if not last_user:
        return "off", None
    if _PURE_GREETING_RE.match(last_user):
        return "off", None
    if _DEEP_THINK_RE.search(last_user) or len(last_user) > 450:
        return "high", None
    if _CODE_THINK_RE.search(last_user):
        if (
            len(last_user) <= 140
            and last_user.count("\n") < 2
            and re.search(r"\b(write|create|save)\b", last_user, re.IGNORECASE)
            and not re.search(r"\b(fix|bug|error|patch|carefully|verify|check|test|pytest)\b", last_user, re.IGNORECASE)
        ):
            return "low", 2000
        return "medium", 5600
    if len(last_user) > 160 or last_user.count("\n") >= 2:
        return "medium", 5600
    if _RESEARCH_THINK_RE.search(last_user) or _ANALYTICAL_SHORT_RE.search(last_user):
        return "low", 2400
    if _SIMPLE_CMD_RE.search(last_user) and len(last_user) <= 45:
        return "off", None
    if len(last_user) <= 20:
        return "off", None
    return "low", 2400


def resolve_adaptive_temperature(
    user_text: str,
    *,
    explicit_temp: float | None = None,
    step: int = 0,
    gate: dict[str, Any] | None = None,
    plan_active: bool = False,
    strict_facts: bool = False,
) -> float:
    """Choose task-adaptive sampling temperature for higher accuracy and MTP acceptance."""
    if explicit_temp is not None:
        return float(explicit_temp)
    if strict_facts:
        return 0.0
    clean_u = _RUNTIME_HEADER_RE.sub("", user_text or "").strip()
    lane = str((((gate or {}).get("answers") or {}).get("route_lane") or {}).get("choice") or "")
    has_path = "/" in clean_u and bool(re.search(r"(?:^|\s)(?:~?/|\./|\.\./)[\w./-]+", clean_u))
    if (
        step > 0
        or plan_active
        or lane in ("workspace", "plan_workflow")
        or _CODE_THINK_RE.search(clean_u)
        or _DEEP_THINK_RE.search(clean_u)
        or has_path
    ):
        return 0.15
    if lane == "web_live" or _LIVE_FACT_RE.search(clean_u):
        return 0.2
    return 0.6


def soft_think_budget_for(mode: str, *, messages: list[dict[str, Any]] | None = None, step: int = 0) -> tuple[str, int | None]:
    """Resolve user-selected mode (`off`..`xhigh`, `auto`, or `smart-high`) into `(wire_level, soft_char_cap)`."""
    if mode == "auto":
        return classify_turn_thinking(messages or [], step=step)
    if mode == "smart-high":
        lvl, cap, _label = resolve_gate_thinking("smart-high", messages or [], step=step)
        return lvl, cap
    if mode in THINKING_LEVELS:
        return mode, None
    return "medium", None


def parse_workflow_steps(plan_txt: str, *, max_steps: int = 6) -> list[dict[str, Any]]:
    """Parse numbered or bulleted draft plan text into structured step-state items."""
    steps: list[dict[str, Any]] = []
    for raw in (plan_txt or "").splitlines():
        line = raw.strip()
        if not line:
            continue
        m = re.match(r"^(?:\d+[.)]|[-*])\s+(.+)$", line)
        goal = (m.group(1) if m else line).strip()
        if len(goal) < 4:
            continue
        steps.append({"id": len(steps) + 1, "goal": goal[:140], "done": False, "note": ""})
        if len(steps) >= max_steps:
            break
    return steps


@dataclass
class WorkflowStepTracker:
    """Compact step-state working memory that records completed takeaways and active focus."""

    steps: list[dict[str, Any]] = field(default_factory=list)
    cursor: int = 0

    @classmethod
    def from_plan_text(cls, plan_txt: str) -> "WorkflowStepTracker":
        return cls(steps=parse_workflow_steps(plan_txt), cursor=0)

    def advance(self, tools_used: list[str], note: str = "") -> None:
        if not self.steps or self.cursor >= len(self.steps):
            return
        cur = self.steps[self.cursor]
        cur["done"] = True
        summary = " ".join((note or "").split())[:110]
        if not summary and tools_used:
            summary = f"ran {', '.join(dict.fromkeys(tools_used))[:90]}"
        cur["note"] = summary or "done"
        self.cursor = min(len(self.steps), self.cursor + 1)

    def summary_prompt(self) -> str:
        if not self.steps:
            return ""
        done_lines = [
            f"- Step {s['id']} OK ({s['note']})"
            for s in self.steps
            if s.get("done")
        ][-3:]
        parts = ["[Step-State Working Memory]"]
        if done_lines:
            parts.extend(done_lines)
        if self.cursor < len(self.steps):
            act = self.steps[self.cursor]
            parts.append(f"Active Step {act['id']}/{len(self.steps)}: {act['goal']}")
        else:
            parts.append("All planned steps complete; verify & synthesize final response cleanly.")
        return "\n".join(parts)[:480]


def should_draft_plan(
    plan_mode: str,
    messages: list[dict[str, Any]],
    gate: dict[str, Any] | None = None,
) -> bool:
    """Decide whether Baymax should draft a short workflow plan before fast execution."""
    if plan_mode == "off":
        return False
    last_user = ""
    for m in reversed(messages):
        if m.get("role") == "user":
            cand = _RUNTIME_HEADER_RE.sub("", _msg_plain_text(m)).strip()
            if cand.startswith("[Referenced folder briefing:") or cand.startswith("[Workspace repo_map AST hint]"):
                continue
            last_user = cand
            break
    if not last_user or _PURE_GREETING_RE.match(last_user):
        return False
    if plan_mode == "on":
        return True
    if is_planning_discussion_request(last_user):
        return False
    answers = (gate or {}).get("answers") or {}
    if (gate or {}).get("head_loaded") and isinstance(answers, dict):
        plan_ans = answers.get("needs_plan") or {}
        lane_ans = answers.get("route_lane") or {}
        if lane_ans.get("route") == "auto" and lane_ans.get("choice") == "plan_workflow":
            return True
        if plan_ans.get("route") == "auto":
            return plan_ans.get("choice") == "draft_plan"
    clean_for_plan = _strip_paths(last_user)
    return bool(
        _AUTONOMY_DIRECTIVE_RE.search(clean_for_plan)
        or _HUGE_PROJECT_RE.search(clean_for_plan)
        or (
            _PLAN_TASK_RE.search(clean_for_plan)
            and (len(clean_for_plan) > 55 or " and " in clean_for_plan.lower() or "," in clean_for_plan)
        )
    )


def resolve_gate_thinking(
    mode: str,
    messages: list[dict[str, Any]],
    *,
    step: int = 0,
    gate: dict[str, Any] | None = None,
    plan_active: bool = False,
) -> tuple[str, int | None, str]:
    """Resolve `(wire_effort, soft_cap, label)` combining Option B gate + plan-then-fast execution."""
    if mode not in ("auto", "smart-high"):
        lvl, cap = soft_think_budget_for(mode, messages=messages, step=step)
        return lvl, cap, lvl

    if mode == "smart-high":
        last_user = ""
        recent_tools: list[str] = []
        for m in reversed(messages):
            role = m.get("role")
            if role == "tool" and not last_user:
                recent_tools.append(_msg_plain_text(m))
            elif role == "user":
                cand = _RUNTIME_HEADER_RE.sub("", _msg_plain_text(m)).strip()
                if cand.startswith("[Referenced folder briefing:") or cand.startswith("[Workspace repo_map AST hint]"):
                    continue
                last_user = cand
                break
        if step == 0 and (
            not last_user
            or _PURE_GREETING_RE.match(last_user)
            or (
                len(last_user) <= 18
                and not _CODE_THINK_RE.search(last_user)
                and not _ANALYTICAL_SHORT_RE.search(last_user)
                and "?" not in last_user
            )
        ):
            return "off", None, "smart-high->off"
        if recent_tools:
            joined = "\n".join(recent_tools).lower()
            has_err = any(
                k in joined
                for k in ("traceback", "error:", "failed", "exception", "exit_code: 1", "exit_code: 2", "invalid json")
            )
            if has_err:
                return "high", 7200, "smart-high-recover->high"
            is_web_bundle = '"today"' in joined and ('"sources"' in joined or '"results"' in joined)
            if is_web_bundle:
                return "low", 2400, "smart-high-web->low"
            return "off", None, "smart-high-exec->off"
        lane_choice = str((((gate or {}).get("answers") or {}).get("route_lane") or {}).get("choice") or "")
        if (
            _DEEP_THINK_RE.search(last_user)
            or _HUGE_PROJECT_RE.search(last_user)
            or len(last_user) > 220
            or lane_choice == "plan_workflow"
            or plan_active
        ):
            return "xhigh", None, "smart-high->xhigh"
        if _SIMPLE_CMD_RE.search(last_user) and len(last_user) <= 55:
            return "low", 2000, "smart-high->low"
        return "high", 7200, "smart-high->high"

    if plan_active:
        recent_err = False
        for m in reversed(messages):
            if m.get("role") == "tool":
                txt = _msg_plain_text(m).lower()
                if any(
                    k in txt
                    for k in (
                        "traceback",
                        "error:",
                        "failed",
                        "exception",
                        "exit_code: 1",
                        "exit_code: 2",
                        "invalid json",
                        "not found",
                        "no match",
                        "permission denied",
                        "requires elevated",
                        "not root",
                    )
                ):
                    recent_err = True
                    break
            elif m.get("role") == "user":
                break
        if recent_err:
            return "medium", 4200, "plan-recover->medium"
        return "off", None, "plan-exec->off"

    last_user = ""
    for m in reversed(messages):
        if m.get("role") == "user":
            cand = _RUNTIME_HEADER_RE.sub("", _msg_plain_text(m)).strip()
            if cand.startswith("[Referenced folder briefing:") or cand.startswith("[Workspace repo_map AST hint]"):
                continue
            last_user = cand
            break

    is_deep = bool(last_user and (_DEEP_THINK_RE.search(last_user) or len(last_user) > 360))
    if step == 0 and (gate or {}).get("head_loaded"):
        think_ans = ((gate or {}).get("answers") or {}).get("think_effort") or {}
        if think_ans.get("route") == "auto" and think_ans.get("choice") in ("off", "low", "medium"):
            ch = str(think_ans["choice"])
            if is_deep and ch in ("low", "medium"):
                return "high", None, f"gate->{ch}->high"
            if is_deep and ch == "off":
                return "medium", 5600, "gate->off->medium"
            cap = 2400 if ch == "low" else (5600 if ch == "medium" else None)
            return ch, cap, f"gate->{ch}"

    lvl, cap = classify_turn_thinking(messages, step=step)
    return lvl, cap, f"auto->{lvl}"


def repair_tool_json_args(raw_args: str | dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
    """Parse tool-call arguments cleanly with lightweight syntax repair, never returning silent `{}` on failure."""
    if isinstance(raw_args, dict):
        return dict(raw_args), None
    text = str(raw_args or "").strip()
    if not text:
        return {}, None
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed, None
        return None, f"Tool arguments must be a JSON object, got {type(parsed).__name__}."
    except json.JSONDecodeError as orig_exc:
        candidate = text
        if candidate.startswith("```"):
            candidate = re.sub(r"^```[a-zA-Z0-9_-]*\s*|\s*```$", "", candidate).strip()
        candidate = _TRAILING_COMMA_RE.sub(r"\1", candidate)
        for attempt in (candidate,):
            try:
                parsed2 = json.loads(attempt)
                if isinstance(parsed2, dict):
                    return parsed2, None
            except json.JSONDecodeError:
                pass
        try:
            lit = ast.literal_eval(candidate)
            if isinstance(lit, dict):
                return dict(lit), None
        except (ValueError, SyntaxError):
            pass
        return None, f"Invalid JSON tool arguments ({orig_exc.msg}): {text[:160]}"


def _coerce_xml_arg(val: str) -> Any:
    s = val.strip()
    if not s:
        return ""
    if s in ("true", "false"):
        return s == "true"
    if (s.startswith("{") and s.endswith("}")) or (s.startswith("[") and s.endswith("]")):
        try:
            return json.loads(s)
        except ValueError:
            return val
    if re.fullmatch(r"-?\d+", s):
        try:
            return int(s)
        except ValueError:
            return val
    return val


def split_safe_stream_chunk(buf: str) -> tuple[str, str]:
    """Hold potential `<tool_call` tags while streaming so raw tool markup never prints to stdout."""
    if not buf:
        return "", ""
    low = buf.lower()
    for needle in ("<tool_call", "</tool_call"):
        idx = low.find(needle)
        if idx != -1:
            return buf[:idx], buf[idx:]
    # Hold trailing partial prefix of `<tool_call>` or `</tool_call>` until next chunk resolves it.
    last_lt = buf.rfind("<")
    if last_lt != -1:
        tail = low[last_lt:]
        if "<tool_call>".startswith(tail) or "</tool_call>".startswith(tail):
            return buf[:last_lt], buf[last_lt:]
    return buf, ""


def recover_tool_calls_from_text(text: str) -> tuple[str, list[dict[str, Any]]]:
    """Extract leaked XML or JSON `<tool_call>` blocks from plain assistant text and strip dangling tags."""
    if not text or ("<tool_call" not in text.lower() and "</tool_call" not in text.lower()):
        return text, []

    recovered: list[dict[str, Any]] = []
    for idx, m in enumerate(_XML_TOOL_BLOCK_RE.finditer(text)):
        inner = m.group(1).strip()
        if not inner:
            continue
        if inner.startswith("{"):
            try:
                obj = json.loads(_TRAILING_COMMA_RE.sub(r"\1", inner))
                name = str(obj.get("name") or (obj.get("function") or {}).get("name") or "").strip()
                args = obj.get("arguments")
                if args is None and isinstance(obj.get("function"), dict):
                    args = obj["function"].get("arguments")
                if isinstance(args, str):
                    args_str = args
                else:
                    args_str = json.dumps(args if isinstance(args, dict) else {}, ensure_ascii=False)
                if name:
                    recovered.append(
                        {
                            "id": f"call_xml_{idx}",
                            "type": "function",
                            "function": {"name": name, "arguments": args_str},
                        }
                    )
                    continue
            except ValueError:
                pass

        # Qwen3.6/3.8 `<function=name><parameter=k>v</parameter></function>` or `<arg_key>` style
        m_fn = re.match(r"^(?:<function=)?([A-Za-z0-9_.:-]+)>?", inner)
        if not m_fn:
            continue
        fn_name = m_fn.group(1).strip()
        args_dict: dict[str, Any] = {}
        for km in _XML_ARG_PAIR_RE.finditer(inner):
            args_dict[km.group(1).strip()] = _coerce_xml_arg(km.group(2))
        for pm in _XML_PARAM_RE.finditer(inner):
            args_dict[pm.group(1).strip()] = _coerce_xml_arg(pm.group(2))
        recovered.append(
            {
                "id": f"call_xml_{idx}",
                "type": "function",
                "function": {"name": fn_name, "arguments": json.dumps(args_dict, ensure_ascii=False)},
            }
        )

    cleaned = _XML_TOOL_BLOCK_RE.sub("", text) if recovered else text
    # Strip any truncated/dangling `<tool_call>` tail so raw markup never prints to the user.
    cleaned = _DANGLING_TOOL_TAG_RE.sub("", cleaned).strip()
    return cleaned, recovered


@dataclass
class ServerStatus:
    """Snapshot from baymax_engine /health, /v1/models, and /profile."""

    online: bool
    state: str = "offline"
    model_id: str | None = None
    context_tokens: int | None = None
    max_tokens: int | None = None
    rss_gb: float | None = None
    last_tok_s: float | None = None
    last_profile: dict[str, Any] = field(default_factory=dict)
    error: str | None = None


@dataclass
class StreamEvent:
    """Event emitted while streaming a chat completion."""

    kind: str  # "reasoning" | "content" | "tool_calls" | "usage" | "done"
    text: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    usage: dict[str, int] = field(default_factory=dict)
    finish_reason: str | None = None
    timings: dict[str, Any] = field(default_factory=dict)


def build_chat_payload(
    *,
    model: str,
    messages: list[dict[str, Any]],
    thinking_level: str,
    tools: list[dict[str, Any]] | None,
    temperature: float | None = None,
    max_tokens: int | None = None,
    response_format: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a baymax_engine `/v1/chat/completions` payload."""
    if thinking_level not in THINKING_LEVELS:
        raise ValueError(f"Unsupported thinking level {thinking_level!r}; expected one of {THINKING_LEVELS}")

    enable_thinking = thinking_level != "off"
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": True,
        "stream_options": {"include_usage": True},
        "reasoning_effort": thinking_level,
        "enable_thinking": enable_thinking,
        "preserve_thinking": True,
    }
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"
    if temperature is not None:
        payload["temperature"] = temperature
    if max_tokens is not None:
        payload["max_tokens"] = max_tokens
    if response_format is not None:
        if not isinstance(response_format, dict):
            raise ValueError("response_format must be a dict")
        if tools:
            raise ValueError("response_format cannot be combined with tools")
        payload["response_format"] = response_format
    return payload


class BaymaxClient:
    """Async client for baymax_engine's local server."""

    def __init__(self, base_url: str = "http://127.0.0.1:8000", api_key: str = "local") -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key or "local"

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    async def fetch_status(self) -> ServerStatus:
        """Query /health, /v1/models, and /profile concurrently without raising on offline server."""
        try:
            async with httpx.AsyncClient(timeout=2.0) as client:
                health_resp, models_resp, prof_resp = await asyncio.gather(
                    client.get(f"{self.base_url}/health", headers=self._headers()),
                    client.get(f"{self.base_url}/v1/models", headers=self._headers()),
                    client.get(f"{self.base_url}/profile", headers=self._headers()),
                    return_exceptions=True,
                )
        except httpx.HTTPError as exc:
            return ServerStatus(online=False, state="offline", error=str(exc))

        if isinstance(health_resp, BaseException):
            return ServerStatus(online=False, state="offline", error=str(health_resp))
        health = health_resp.json() if health_resp.status_code == 200 else {}
        models_data = (
            models_resp.json().get("data", [])
            if not isinstance(models_resp, BaseException) and models_resp.status_code == 200
            else []
        )
        profile = (
            prof_resp.json()
            if not isinstance(prof_resp, BaseException) and prof_resp.status_code == 200
            else {}
        )

        model_id = health.get("model") or (models_data[0].get("id") if models_data else None)
        rss_gb = None
        sys_info = health.get("system")
        if isinstance(sys_info, dict):
            if isinstance(sys_info.get("engine_rss_gb"), (int, float)):
                rss_gb = float(sys_info["engine_rss_gb"])
            elif isinstance(sys_info.get("rss_bytes"), (int, float)):
                rss_gb = float(sys_info["rss_bytes"]) / 1e9

        last_tok_s = None
        last_profile: dict[str, Any] = {}
        last_turn = health.get("last_turn")
        if isinstance(last_turn, dict) and isinstance(last_turn.get("tokens_per_second"), (int, float)):
            last_tok_s = float(last_turn["tokens_per_second"])
        turns = profile.get("turns") if isinstance(profile, dict) else None
        if isinstance(turns, list) and turns:
            last_profile = dict(turns[-1])
            wall = last_profile.get("wall_s")
            comp = last_profile.get("completion_tokens")
            if last_tok_s is None and isinstance(wall, (int, float)) and wall > 0 and isinstance(comp, (int, float)):
                last_tok_s = float(comp) / float(wall)

        raw_state = health.get("state") or ("ready" if health.get("status") == "ok" else None)
        return ServerStatus(
            online=True,
            state=str(raw_state or ("ready" if model_id else "loading")),
            model_id=model_id,
            context_tokens=health.get("context_tokens"),
            max_tokens=health.get("max_tokens"),
            rss_gb=rss_gb,
            last_tok_s=last_tok_s,
            last_profile=last_profile,
        )

    async def eval_baymax_gate(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        dump_hidden: bool = False,
        cache_slot: int = 0,
    ) -> dict[str, Any] | None:
        """Query Option B `<0.1ms` conformal head over prefilled hidden state (`/v1/baymax/gate`)."""
        if not messages:
            return None
        payload: dict[str, Any] = {
            "messages": messages,
            "dump_hidden": bool(dump_hidden),
            "cache_slot": int(cache_slot),
        }
        if model:
            payload["model"] = model
        if tools:
            payload["tools"] = tools
        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(connect=2.0, read=60.0, write=10.0, pool=5.0)) as client:
                r = await client.post(
                    f"{self.base_url}/v1/baymax/gate",
                    headers={"Authorization": f"Bearer {self.api_key}"},
                    json=payload,
                )
                if r.status_code != 200:
                    return None
                data = r.json()
                return data if isinstance(data, dict) else None
        except (httpx.HTTPError, ValueError):
            return None

    async def warm_static_prefix(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str,
        tools: list[dict[str, Any]] | None = None,
        timeout_s: float = 90.0,
    ) -> bool:
        """Pre-warm slot 0 + prefix cache on the invariant system/tools prefix (`max_tokens=1`)."""
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": False,
            "max_tokens": 1,
            "reasoning_effort": "off",
            "enable_thinking": False,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        try:
            async with httpx.AsyncClient(timeout=timeout_s) as client:
                r = await client.post(
                    f"{self.base_url}/v1/chat/completions",
                    headers=self._headers(),
                    json=payload,
                )
                return r.status_code == 200
        except (httpx.HTTPError, ValueError, RuntimeError):
            return False

    async def stream_chat(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        thinking_level: str,
        tools: list[dict[str, Any]] | None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> AsyncIterator[StreamEvent]:
        """Stream chat completion chunks from baymax_engine."""
        payload = build_chat_payload(
            model=model,
            messages=messages,
            thinking_level=thinking_level,
            tools=tools,
            temperature=temperature,
            max_tokens=max_tokens,
            response_format=response_format,
        )
        tool_acc: dict[int, dict[str, Any]] = {}
        finish_reason: str | None = None

        req_headers = dict(self._headers())
        req_headers["X-Baymax-Tool-Stream"] = "1"
        timeout = httpx.Timeout(connect=10.0, read=600.0, write=30.0, pool=10.0)
        async with httpx.AsyncClient(timeout=timeout) as client:
            async with client.stream(
                "POST",
                f"{self.base_url}/v1/chat/completions",
                headers=req_headers,
                json=payload,
            ) as resp:
                if resp.status_code >= 400:
                    body = await resp.aread()
                    detail = body.decode("utf-8", errors="replace")
                    raise RuntimeError(f"baymax_engine HTTP {resp.status_code}: {detail}")

                async with contextlib.aclosing(resp.aiter_lines()) as lines:
                    async for line in lines:
                        if not line or not line.startswith("data:"):
                            continue
                        raw = line[5:].strip()
                        if raw == "[DONE]":
                            break
                        try:
                            chunk = json.loads(raw)
                        except ValueError:
                            continue
                        if not isinstance(chunk, dict):
                            continue
                        chunk_usage = chunk.get("usage") if isinstance(chunk.get("usage"), dict) else {}
                        chunk_timings = chunk.get("timings") if isinstance(chunk.get("timings"), dict) else {}
                        if chunk_usage or chunk_timings:
                            yield StreamEvent(kind="usage", usage=chunk_usage, timings=chunk_timings)
                        choices = chunk.get("choices") or []
                        if not choices:
                            continue
                        choice = choices[0]
                        if choice.get("finish_reason"):
                            finish_reason = choice["finish_reason"]
                        delta = choice.get("delta") or {}

                        r_text = delta.get("reasoning_content")
                        if r_text:
                            yield StreamEvent(kind="reasoning", text=r_text)

                        c_text = delta.get("content")
                        if c_text:
                            yield StreamEvent(kind="content", text=c_text)

                        ts = delta.get("tool_stream")
                        if isinstance(ts, dict):
                            def _safe_int(v: Any) -> int:
                                try:
                                    return int(v or 0)
                                except (TypeError, ValueError):
                                    return 0
                            yield StreamEvent(
                                kind="tool_delta",
                                text=str(ts.get("name") or "tool"),
                                usage={
                                    "chars": _safe_int(ts.get("chars")),
                                    "lines": _safe_int(ts.get("lines")),
                                },
                                timings={
                                    "index": _safe_int(ts.get("index")),
                                    "path": str(ts.get("path") or ""),
                                    "arg_key": str(ts.get("arg_key") or ""),
                                    "chunk": str(ts.get("chunk") or ""),
                                    "state": str(ts.get("state") or "writing"),
                                },
                            )

                        for tc in delta.get("tool_calls") or []:
                            idx = int(tc.get("index", 0))
                            entry = tool_acc.setdefault(
                                idx,
                                {
                                    "id": tc.get("id") or f"call_{idx}",
                                    "type": "function",
                                    "function": {"name": "", "arguments": ""},
                                },
                            )
                            if tc.get("id"):
                                entry["id"] = tc["id"]
                            fn = tc.get("function") or {}
                            if fn.get("name"):
                                entry["function"]["name"] += fn["name"]
                            if fn.get("arguments"):
                                entry["function"]["arguments"] += fn["arguments"]
                            yield StreamEvent(
                                kind="tool_delta",
                                text=entry["function"]["name"] or f"tool#{idx + 1}",
                                usage={"chars": len(entry["function"]["arguments"])},
                            )

        if tool_acc:
            ordered = [tool_acc[k] for k in sorted(tool_acc)]
            yield StreamEvent(kind="tool_calls", tool_calls=ordered)
        yield StreamEvent(kind="done", finish_reason=finish_reason)


# Backwards-compatible alias for internal callers/tests.
ColibriClient = BaymaxClient
