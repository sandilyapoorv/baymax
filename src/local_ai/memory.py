"""Persistent memory, learned lessons, chat archives, and invariant system prefix for Baymax."""

from __future__ import annotations

import json
import os
import re
import time
import uuid
from pathlib import Path
from typing import Any

def current_datetime_context() -> str:
    """Return authoritative local date string (day-stable to preserve multi-turn KV prefix cache)."""
    override = os.environ.get("BAYMAX_CURRENT_DATE", "").strip()
    if override:
        return override
    return time.strftime("%Y-%m-%d (%a)")


def build_system_prompt(profile: Any | None = None) -> str:
    """Build the compact (<2000 char) invariant system prompt personalized from UserProfile."""
    user_label = "the user"
    hw_summary = "Linux/POSIX local host, Baymax Engine"
    role_bit = ""
    if profile is not None:
        uname = str(getattr(profile, "user_name", "") or "").strip()
        if uname:
            user_label = uname
        parts = []
        os_l = str(getattr(profile, "os_label", "") or "").strip()
        cpu_l = str(getattr(profile, "cpu_label", "") or "").strip()
        ram_g = float(getattr(profile, "ram_total_gib", 0.0) or 0.0)
        if os_l:
            parts.append(os_l)
        if cpu_l:
            parts.append(cpu_l[:32])
        if ram_g > 0:
            parts.append(f"{ram_g:.0f} GiB RAM")
        parts.append("Baymax Engine")
        hw_summary = ", ".join(parts)
        rn = str(getattr(profile, "role_notes", "") or "").strip()
        if rn:
            role_bit = f"User focus: {rn[:120]}\n"
    return (
        f"You are Baymax (made by Apoorv Sandilya), {user_label}'s grounded, principled engineering partner "
        f"({hw_summary}).\n"
        + role_bit
        + "Principles:\n"
        "1. Plan vs Execute: In normal chat, when planning/exploring/recommending, DO NOT write files — inspect read-only if useful, give a recommendation + ordered plan + open choices, and ask if it looks good before building. Mutate only after approval, a direct build/edit command, or `/auto`.\n"
        "2. Execute Thoroughly: Once approved/building/`/auto`, decide sensibly and finish end-to-end without filler questions. Never fake a 'Final Deliverable' before writing & verifying files.\n"
        "3. Local-first self-healing: if a tool/SDK is missing or a package manager needs root, install in user space (`~/.local/opt/<tool>` + `~/.local/bin/`, `.venv/`, project wrapper) and continue. Only ask for root/sudo, hardware, secrets, or destructive ops.\n"
        "4. Honesty & Memory: `[today: ...]` is authoritative; read before editing, prefer `edit_file`/`multi_edit`, verify output, never invent chassis specs from bus scans or run GUI apps with `--version` (`flatpak info`/`rpm -q`). Save prefs via `load_tools(groups=[\"memory\"])` + `save_lesson`/`remember_fact`.\n"
        "Playbooks (read via `read_file` ONLY when task matches; never unprompted): `skills/{android,web,deploy,ai-models,linux-sys}.md`.\n"
        "Tools: `read_symbol`/`find_references`, `spawn_worker`, `kb_search`, `run_checks`, `load_tools` (`git`|`edit`|`system`|`download`|`memory`). 1-line status before tools; `background=true` for slow installs.\n"
        "- Autonomous internet decision:\n"
        "  * Call `web_research`/`web_search` for post-cutoff facts, models, docs/APIs, or uncertain specs; skip for local files/math.\n"
        "  * NEVER copy the user's raw sentence into `query`; use 2-6 keywords + `category`.\n"
        "Format: concise headings, tagged code blocks, backticks, crisp `<think>` (Intent -> Plan -> Tools)."
    )


BAYMAX_SYSTEM_PROMPT = build_system_prompt(None)


class BaymaxMemoryStore:
    """Stores persistent facts, learned takeaways, and chat logs under `<root>/.baymax`."""

    def __init__(self, state_root: Path | None = None) -> None:
        base = state_root or Path(
            os.environ.get("BAYMAX_MEMORY_DIR", str(Path(__file__).resolve().parents[2] / ".baymax"))
        )
        self.root = base.expanduser().resolve()
        self.memory_dir = self.root / "memory"
        self.learned_dir = self.root / "learned"
        self.chats_dir = self.root / "chats"
        for d in (self.memory_dir, self.learned_dir, self.chats_dir):
            d.mkdir(parents=True, exist_ok=True)
        self.session_id = f"{time.strftime('%Y-%m-%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        self.chat_jsonl = self.chats_dir / f"{self.session_id}.jsonl"
        self._kb = None

    @property
    def kb(self):
        """Lazily open SQLite FTS5 + vector knowledge base inside `<root>/.baymax/kb.db`."""
        if self._kb is None:
            from .kb import BaymaxKnowledgeBase

            self._kb = BaymaxKnowledgeBase(self.root / "kb.db")
        return self._kb

    @property
    def gate_logs_jsonl(self) -> Path:
        return self.learned_dir / "gate_logs.jsonl"

    def log_gate_turn(self, record: dict[str, Any]) -> None:
        """Append one turn's gate decision + performance telemetry for future recalibration."""
        entry = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), **record}
        try:
            with self.gate_logs_jsonl.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
        except OSError:
            pass

    def gate_stats(self) -> dict[str, Any]:
        """Summarize logged Option B gate accuracy/speed outcomes from `gate_logs.jsonl`."""
        if not self.gate_logs_jsonl.is_file():
            return {
                "turns": 0,
                "lanes": {},
                "inferred_lanes": {},
                "mismatches": 0,
                "recalibratable_rows": 0,
                "avg_decode_tok_s": None,
                "avg_conf": None,
            }
        lanes: dict[str, int] = {}
        inferred_lanes: dict[str, int] = {}
        toks: list[float] = []
        confs: list[float] = []
        turns = 0
        mismatches = 0
        recalibratable_rows = 0
        for ln in self.gate_logs_jsonl.read_text(encoding="utf-8", errors="replace").splitlines():
            ln = ln.strip()
            if not ln:
                continue
            try:
                obj = json.loads(ln)
            except ValueError:
                continue
            turns += 1
            lane = str(obj.get("gate_lane") or "unknown")
            lanes[lane] = lanes.get(lane, 0) + 1
            inferred = obj.get("inferred_labels")
            if isinstance(inferred, dict):
                inf_lane = str(inferred.get("route_lane") or "")
                if inf_lane:
                    inferred_lanes[inf_lane] = inferred_lanes.get(inf_lane, 0) + 1
                if str(obj.get("prompt") or "").strip() and inf_lane:
                    recalibratable_rows += 1
            if obj.get("mismatch") is True:
                mismatches += 1
            if isinstance(obj.get("decode_tok_s"), (int, float)):
                toks.append(float(obj["decode_tok_s"]))
            if isinstance(obj.get("conf_score"), (int, float)):
                confs.append(float(obj["conf_score"]))
        return {
            "turns": turns,
            "lanes": lanes,
            "inferred_lanes": inferred_lanes,
            "mismatches": mismatches,
            "recalibratable_rows": recalibratable_rows,
            "avg_decode_tok_s": round(sum(toks) / len(toks), 1) if toks else None,
            "avg_conf": round(sum(confs) / len(confs), 2) if confs else None,
        }

    @staticmethod
    def _infer_labels_from_correction(
        prompt: str,
        correction: str,
        *,
        fallback_lane: str = "",
    ) -> dict[str, str]:
        txt = f"{prompt} {correction}".lower()
        if any(k in txt for k in ("web", "search", "fetch_url", "web_research", "latest", "online", "docs", "huggingface", "github")):
            lane = "web_live"
            if any(k in txt for k in ("qwen", "gemma", "llama", "deepseek", "hf", "huggingface", "gguf", "model")):
                web_cat = "models"
            elif any(k in txt for k in ("github", "code", "bug", "error", "api", "pytest")):
                web_cat = "code"
            elif any(k in txt for k in ("news", "today", "recent", "release")):
                web_cat = "news"
            elif any(k in txt for k in ("docs", "manual", "reference", "spec")):
                web_cat = "docs"
            else:
                web_cat = "general"
        elif any(k in txt for k in ("plan", "step", "multi-file", "refactor", "build", "and run")):
            lane = "plan_workflow"
            web_cat = ""
        elif any(k in txt for k in ("file", "edit", "read", "git", "pytest", "run_checks", "system_logs", "command", "code")):
            lane = "workspace"
            web_cat = ""
        else:
            lane = fallback_lane if fallback_lane in ("chat_direct", "web_live", "workspace", "plan_workflow") else "chat_direct"
            web_cat = ""

        if any(k in txt for k in ("deep think", "think harder", "high think", "reason more", "step by step")):
            think = "medium"
        elif any(k in txt for k in ("no think", "skip think", "thinking off", "fast")):
            think = "off"
        elif lane in ("web_live", "plan_workflow"):
            think = "low" if lane == "web_live" else "medium"
        else:
            think = "low"

        needs_plan = "draft_plan" if lane == "plan_workflow" else "direct"
        return {
            "route_lane": lane,
            "web_cat": web_cat,
            "think_effort": think,
            "needs_plan": needs_plan,
        }

    def record_user_feedback(
        self,
        *,
        prompt: str,
        positive: bool,
        correction: str = "",
        gate_lane: str = "",
    ) -> dict[str, Any]:
        """Log `/good` or `/bad <what should have been done>` into `gate_logs.jsonl` + lessons/kb.db."""
        clean_p = " ".join((prompt or "").split())[:600]
        clean_c = " ".join((correction or "").split())[:800]
        override = (
            self._infer_labels_from_correction(clean_p, clean_c, fallback_lane=gate_lane)
            if (clean_c or not positive)
            else None
        )
        record: dict[str, Any] = {
            "prompt": clean_p,
            "feedback": "good" if positive else "bad",
            "correction": clean_c,
            "gate_lane": gate_lane or "unknown",
            "mismatch": bool(not positive),
        }
        if override:
            record["override_labels"] = override
        self.log_gate_turn(record)

        lesson_saved = False
        if clean_c:
            title = f"Correction: {(clean_p or 'last turn')[:64]}"
            takeaway = (
                f"Prompt: {clean_p[:160]} | What should have been done: {clean_c[:420]}"
                if clean_p
                else f"What should have been done: {clean_c[:420]}"
            )
            self.save_lesson(title=title, takeaway=takeaway, tags=["user-correction", "feedback"])
            self.kb.upsert_episode(
                title=title,
                problem=clean_p or "User correction feedback",
                fix=f"What should have been done: {clean_c}",
                tags=["user-correction"],
            )
            lesson_saved = True
        return {"ok": True, **record, "lesson_saved": lesson_saved}

    @property
    def facts_file(self) -> Path:
        return self.memory_dir / "facts.json"

    @property
    def lessons_jsonl(self) -> Path:
        return self.learned_dir / "lessons.jsonl"

    @property
    def lessons_md(self) -> Path:
        return self.learned_dir / "lessons.md"

    def load_facts(self) -> dict[str, dict[str, Any]]:
        try:
            raw = json.loads(self.facts_file.read_text(encoding="utf-8"))
            return raw if isinstance(raw, dict) else {}
        except (OSError, ValueError):
            return {}

    def remember_fact(self, key: str, value: str, category: str = "general") -> dict[str, Any]:
        clean_key = key.strip().lower().replace(" ", "_")
        facts = self.load_facts()
        entry = {
            "value": value.strip(),
            "category": category.strip() or "general",
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        facts[clean_key] = entry
        self.facts_file.write_text(json.dumps(facts, indent=2) + "\n", encoding="utf-8")
        return {"key": clean_key, **entry}

    def load_lessons(self) -> list[dict[str, Any]]:
        if not self.lessons_jsonl.is_file():
            return []
        items: list[dict[str, Any]] = []
        for line in self.lessons_jsonl.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                items.append(json.loads(line))
            except ValueError:
                continue
        return items

    def save_lesson(self, title: str, takeaway: str, tags: list[str] | None = None) -> dict[str, Any]:
        entry = {
            "title": title.strip(),
            "takeaway": takeaway.strip(),
            "tags": [t.strip() for t in (tags or []) if t.strip()],
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        with self.lessons_jsonl.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")
        if not self.lessons_md.is_file():
            self.lessons_md.write_text("# Baymax Learned Lessons\n\n", encoding="utf-8")
        with self.lessons_md.open("a", encoding="utf-8") as fh:
            fh.write(f"- **{entry['title']}:** {entry['takeaway']}\n")
        return entry

    def recall(self, query: str = "", limit: int = 8) -> dict[str, Any]:
        q = query.strip().lower()
        facts = self.load_facts()
        lessons = self.load_lessons()
        matched_facts = [
            {"key": k, **v}
            for k, v in facts.items()
            if not q or q in k.lower() or q in str(v.get("value", "")).lower() or q in str(v.get("category", "")).lower()
        ]
        matched_lessons = [
            item
            for item in reversed(lessons)
            if not q
            or q in str(item.get("title", "")).lower()
            or q in str(item.get("takeaway", "")).lower()
            or any(q in str(t).lower() for t in item.get("tags", []))
        ]
        return {"facts": matched_facts[:limit], "lessons": matched_lessons[:limit]}

    def start_new_session(self) -> str:
        """Rotate to a fresh conversation JSONL archive."""
        self.session_id = f"{time.strftime('%Y-%m-%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        self.chat_jsonl = self.chats_dir / f"{self.session_id}.jsonl"
        return self.session_id

    def reset_brain(self) -> dict[str, int]:
        """Erase all chats, facts, learned lessons, gate logs, and KB database (fresh brain).

        Preserves model weights and `calib_hidden_cache.json` hardware calibration data.
        """
        removed = {"chats": 0, "facts": 0, "lessons": 0, "gate_logs": 0, "kb_files": 0}
        self._kb = None
        for fp in list(self.chats_dir.glob("*.jsonl")):
            try:
                fp.unlink()
                removed["chats"] += 1
            except OSError:
                pass
        if self.facts_file.is_file():
            try:
                self.facts_file.unlink()
                removed["facts"] += 1
            except OSError:
                pass
        for lf in (self.lessons_jsonl, self.lessons_md):
            if lf.is_file():
                try:
                    lf.unlink()
                    removed["lessons"] += 1
                except OSError:
                    pass
        if self.gate_logs_jsonl.is_file():
            try:
                self.gate_logs_jsonl.unlink()
                removed["gate_logs"] += 1
            except OSError:
                pass
        for suffix in ("kb.db", "kb.db-wal", "kb.db-shm"):
            kf = self.root / suffix
            if kf.is_file():
                try:
                    kf.unlink()
                    removed["kb_files"] += 1
                except OSError:
                    pass
        self.start_new_session()
        return removed

    def log_message(self, role: str, content: str) -> None:
        if not content:
            return
        record = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "role": role, "content": content[:8000]}
        with self.chat_jsonl.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    def list_conversations(self, limit: int = 30) -> list[dict[str, Any]]:
        """Return newest-first saved chat summaries from `.baymax/chats/*.jsonl`."""
        sessions: list[dict[str, Any]] = []
        files = sorted(self.chats_dir.glob("*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True)
        for fp in files:
            rows: list[dict[str, Any]] = []
            for ln in fp.read_text(encoding="utf-8", errors="replace").splitlines():
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    obj = json.loads(ln)
                    if isinstance(obj, dict) and obj.get("role") and obj.get("content"):
                        rows.append(obj)
                except ValueError:
                    continue
            if not rows:
                continue
            first_user = next((str(r["content"]) for r in rows if r.get("role") == "user"), str(rows[0]["content"]))
            title = " ".join(first_user.split())
            if len(title) > 36:
                title = title[:33].rstrip() + "..."
            ts_raw = str(rows[-1].get("ts") or "")
            stamp = ts_raw[5:16].replace("T", " ") if len(ts_raw) >= 16 else fp.stem[:15]
            sessions.append(
                {
                    "session_id": fp.stem,
                    "title": title or fp.stem,
                    "updated_at": stamp,
                    "turns": len(rows),
                    "path": str(fp),
                }
            )
            if len(sessions) >= limit:
                break
        return sessions

    def load_conversation(self, session_id: str) -> list[dict[str, str]]:
        """Load messages from a prior session and switch active log to append to it cleanly."""
        target = (self.chats_dir / f"{session_id}.jsonl").resolve()
        if not target.is_file() or target.parent != self.chats_dir.resolve():
            return []
        loaded: list[dict[str, str]] = []
        for ln in target.read_text(encoding="utf-8", errors="replace").splitlines():
            ln = ln.strip()
            if not ln:
                continue
            try:
                obj = json.loads(ln)
            except ValueError:
                continue
            role = str(obj.get("role") or "")
            content = str(obj.get("content") or "")
            if role in ("user", "assistant", "system") and content:
                loaded.append({"role": role, "content": content})
        self.session_id = session_id
        self.chat_jsonl = target
        return loaded

    def build_context_note(self, max_items: int = 5, *, cwd: Path | None = None) -> str:
        """Compact summary placed *after* the byte-0 system prefix so KV prefix stays invariant."""
        facts = self.load_facts()
        lessons = self.load_lessons()
        lines: list[str] = []
        if facts:
            recent = list(facts.items())[-max_items:]
            lines.append("facts: " + "; ".join(f"{k}={v.get('value')}" for k, v in recent))
        if lessons:
            lines.append("lessons: " + "; ".join(f"{it.get('title')}" for it in lessons[-max_items:]))
        if proj_note := self.load_project_instructions(cwd):
            lines.append("project_rules: " + proj_note)
        return " | ".join(lines)

    def load_project_instructions(self, cwd: Path | None = None, *, max_chars: int = 1800) -> str:
        """Walk `~/.baymax/BAYMAX.md` + parent-to-`cwd` `BAYMAX.md`/`AGENTS.md` hierarchy cleanly."""
        candidates: list[Path] = []
        global_guide = self.root / "BAYMAX.md"
        if global_guide.is_file():
            candidates.append(global_guide)
        if cwd is not None:
            resolved = cwd.expanduser().resolve()
            chain = [*reversed(resolved.parents), resolved]
            for folder in chain:
                for name in ("BAYMAX.md", "AGENTS.md"):
                    p = folder / name
                    if p.is_file() and p not in candidates:
                        candidates.append(p)
        snippets: list[str] = []
        used = 0
        for p in candidates:
            try:
                raw = " ".join(p.read_text(encoding="utf-8", errors="replace").split())
            except OSError:
                continue
            if not raw:
                continue
            rem = max_chars - used
            if rem <= 40:
                break
            part = f"[{p.name}] {raw[:rem]}"
            snippets.append(part)
            used += len(part)
        return " ; ".join(snippets)
