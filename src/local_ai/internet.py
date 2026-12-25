"""Live internet access and intent-routed structured JSON search/research for Baymax."""

from __future__ import annotations

import asyncio
import contextlib
import email.utils
import hashlib
import html
import inspect
import json
import math
import os
import re
import shutil
import signal
import time
import xml.etree.ElementTree as ET
from html.parser import HTMLParser
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urljoin, urlparse

import httpx

_USER_AGENT = "Baymax-Local-AI/1.0 (+https://github.com/apoorvsandilya)"

_CODE_QUERY_RE = re.compile(
    r"\b(python|rust|c\+\+|cpp|linux|fedora|bash|zsh|git|github|docker|cuda|vulkan|"
    r"error|exception|traceback|segfault|api|sdk|npm|pip|uv|kotlin|android|gradle|react|"
    r"typescript|javascript|sql|postgres|nginx|systemd|kernel|avx|pytorch|repo|code|library)\b",
    re.IGNORECASE,
)
_MODEL_QUERY_RE = re.compile(
    r"\b(qwen|llama|deepseek|gemma|mistral|mixtral|phi|glm|kimi|olmoe|claude|gemini|gpt|"
    r"gguf|huggingface|hf|safetensors|model|models|llm|llms|vlm|moe|weights|quant|quants|"
    r"lora|finetune|abliterated|heretic|ollama|vllm|llamacpp|llama\.cpp|benchmark)\b",
    re.IGNORECASE,
)
_FRESH_QUERY_RE = re.compile(
    r"\b(latest|newest|recent|recently|today|now|current|currently|2026|2025|release|released|"
    r"launch|launched|announced|update|updated|news|trending|fresh)\b",
    re.IGNORECASE,
)

# Map common model-family keywords to canonical HF stem + official HuggingFace organization.
_HF_FAMILY_SPECS: tuple[tuple[re.Pattern[str], str, str], ...] = (
    (re.compile(r"\bqwen\d*\.?\d*\b", re.IGNORECASE), "qwen", "Qwen"),
    (re.compile(r"\bdeepseek\b", re.IGNORECASE), "deepseek", "deepseek-ai"),
    (re.compile(r"\bllama\d*\b", re.IGNORECASE), "llama", "meta-llama"),
    (re.compile(r"\b(?:medgemma|cellgemma|datagemma|gemma)\d*\b", re.IGNORECASE), "gemma", "google"),
    (re.compile(r"\b(?:mistral|mixtral)\b", re.IGNORECASE), "mistral", "mistralai"),
    (re.compile(r"\bphi[- ]?\d\b", re.IGNORECASE), "phi", "microsoft"),
    (re.compile(r"\bglm[- ]?\d\b", re.IGNORECASE), "glm", "zai-org"),
    (re.compile(r"\bkimi\b", re.IGNORECASE), "kimi", "moonshotai"),
    (re.compile(r"\bunsloth\b", re.IGNORECASE), "unsloth", "unsloth"),
)
_HF_ORG_HINTS: tuple[tuple[re.Pattern[str], str], ...] = tuple(
    (pat, org) for pat, _stem, org in _HF_FAMILY_SPECS
)

_QUERY_STOP_WORDS: frozenset[str] = frozenset(
    {
        "what",
        "when",
        "where",
        "who",
        "which",
        "how",
        "why",
        "are",
        "is",
        "was",
        "were",
        "do",
        "does",
        "did",
        "can",
        "could",
        "tell",
        "me",
        "about",
        "show",
        "give",
        "list",
        "the",
        "and",
        "for",
        "with",
        "from",
        "into",
        "latest",
        "newest",
        "recent",
        "recently",
        "current",
        "currently",
        "new",
        "best",
        "top",
        "models",
        "model",
        "llm",
        "llms",
        "ai",
        "please",
        "hey",
        "hi",
        "to",
        "in",
        "on",
        "of",
        "today",
        "now",
        "2026",
        "2025",
    }
)


def _core_query_terms(query: str, *, limit: int = 8) -> list[str]:
    tokens = [t.strip(".,;:!?").lower() for t in re.findall(r"[A-Za-z0-9_+.-]{2,}", query)]
    core = [t for t in tokens if t and t not in _QUERY_STOP_WORDS]
    return (core or [t for t in tokens if t])[:limit]


def _title_dedup_key(title: str) -> str:
    clean = re.sub(r"\s+[-|·—]\s+[A-Za-z0-9 .,'&]{2,35}$", "", (title or "").strip())
    return re.sub(r"[^a-z0-9]+", "", clean.lower())[:64]

# Short-lived in-process cache so repeated turns/hops skip redundant network round-trips.
_SEARCH_CACHE: dict[tuple[str, int, str, tuple[str, ...]], tuple[float, list[dict[str, Any]]]] = {}
_SEARCH_CACHE_TTL_S = 90.0

_BLOCKED_BODY_RE = re.compile(
    r"(?:\b(?:403 forbidden|just a moment\.\.\.|checking your browser|attention required!\s*\|\s*cloudflare|"
    r"enable javascript and cookies|please verify you are human|verify you are human|"
    r"you don't have permission to access|automated queries|our systems have detected unusual traffic|"
    r"unusual traffic from your computer|captcha-delivery|cf-challenge)\b|^\s*access denied\s*$)",
    re.IGNORECASE | re.MULTILINE,
)
_NOISE_LINE_RE = re.compile(
    r"(affiliate commission|when you purchase through links|subscribe to our newsletter|"
    r"accept all cookies|cookie settings|privacy policy|terms of service|all rights reserved|"
    r"sign up for free|advertisement|skip to main content|read more articles)",
    re.IGNORECASE,
)
_SPEC_TOKEN_RE = re.compile(r"\b\d+(?:\.\d+)?\s*(?:x|gb|gib|tb|mb|mib|ghz|mhz|hz|w|wh|mm|nm|bit|b|k|m|tok/s|gb/s|mt/s)?\b", re.IGNORECASE)


def is_opaque_redirect_url(url: str) -> bool:
    u = str(url or "").lower()
    return "news.google.com/rss/articles/" in u or "edgesuite.net" in u


def shorten_redirect_url(url: str, *, title: str = "", domain: str = "", kb: Any = None) -> str:
    """Replace 350-char opaque redirect URLs with compact persistent `ref:web:<id>` tokens."""
    clean_u = str(url or "").strip()
    if not is_opaque_redirect_url(clean_u):
        return clean_u
    if kb is not None and hasattr(kb, "register_web_ref"):
        try:
            return str(kb.register_web_ref(clean_u, title=title, domain=domain))
        except Exception:
            pass
    digest = hashlib.blake2b(clean_u.encode("utf-8", errors="replace"), digest_size=4).hexdigest()
    return f"ref:web:{digest}"


def _is_usable_fetch_result(res: dict[str, Any]) -> tuple[bool, str]:
    status = int(res.get("status_code") or res.get("status") or 0)
    if status >= 400:
        return False, f"HTTP {status}"
    if res.get("error"):
        return False, str(res.get("error"))[:80]
    title = str(res.get("title") or "").strip()
    body = str(res.get("content") or res.get("main_text") or "").strip()
    if _BLOCKED_BODY_RE.search(f"{title}\n{body[:360]}"):
        return False, "blocked/challenge page"
    has_struct = bool(res.get("headings") or res.get("code_blocks") or res.get("json_data"))
    if len(body) < 12 and not has_struct:
        return False, "empty body"
    return True, ""


def extract_relevant_passages(
    text: str,
    query: str,
    *,
    max_chars: int = 1600,
    max_passages: int = 4,
) -> str:
    """Score prose/table blocks with BM25-like relevance and return the best query-focused passages."""
    raw = (text or "").strip()
    if not raw:
        return ""
    if len(raw) <= max_chars:
        lines = [ln for ln in raw.splitlines() if ln.strip() and not _NOISE_LINE_RE.search(ln)]
        return ("\n".join(lines) or raw)[:max_chars]

    # Build coherent paragraph/table-row blocks without boilerplate lines.
    blocks: list[str] = []
    cur: list[str] = []
    cur_len = 0
    for raw_ln in raw.splitlines():
        ln = " ".join(raw_ln.split())
        if not ln or _NOISE_LINE_RE.search(ln):
            if cur:
                blocks.append("\n".join(cur))
                cur = []
                cur_len = 0
            continue
        is_row = "|" in ln
        if cur and (cur_len + len(ln) > 420 or (is_row and cur_len > 260)):
            blocks.append("\n".join(cur))
            cur = [ln]
            cur_len = len(ln)
        else:
            cur.append(ln)
            cur_len += len(ln) + 1
    if cur:
        blocks.append("\n".join(cur))

    if not blocks:
        return raw[:max_chars]

    q_clean = sanitize_search_query(query)
    q_terms = _core_query_terms(q_clean or query, limit=10)
    if not q_terms:
        joined = "\n\n".join(blocks)
        return joined[:max_chars]

    n_docs = len(blocks)
    df: dict[str, int] = {t: 0 for t in q_terms}
    doc_lows = [b.lower() for b in blocks]
    for low in doc_lows:
        for t in q_terms:
            if t in low:
                df[t] += 1

    phrase = " ".join(q_terms[:3]) if len(q_terms) >= 2 else ""
    scored: list[tuple[float, int]] = []
    for idx, (blk, low) in enumerate(zip(blocks, doc_lows)):
        words_n = max(1, len(low.split()))
        score = 0.0
        matched = 0
        for t in q_terms:
            tf = low.count(t)
            if tf <= 0:
                continue
            matched += 1
            idf = math.log(1.0 + (n_docs - df[t] + 0.5) / (df[t] + 0.5))
            norm_tf = (tf * 2.2) / (tf + 1.2 * (0.35 + 0.65 * (words_n / 45.0)))
            score += idf * norm_tf
        if matched == 0:
            score = 0.05 if idx == 0 else 0.0
        else:
            score += matched * 0.45
            if phrase and phrase in low:
                score += 2.2
            if "|" in blk:
                score += 0.9  # spec tables are high-signal density
            spec_hits = len(_SPEC_TOKEN_RE.findall(blk))
            if spec_hits >= 2:
                score += min(1.2, spec_hits * 0.18)
            if idx < 2:
                score += 0.2
        scored.append((score, idx))

    scored.sort(key=lambda item: (item[0], -item[1]), reverse=True)
    chosen_idxs: list[int] = []
    used = 0
    for sc, idx in scored:
        if sc <= 0.0 and chosen_idxs:
            break
        blk = blocks[idx]
        add_len = len(blk) + (5 if chosen_idxs else 0)
        if chosen_idxs and used + add_len > max_chars:
            if len(blk) > 360 and max_chars - used >= 180:
                continue
            break
        chosen_idxs.append(idx)
        used += add_len
        if len(chosen_idxs) >= max_passages or used >= max_chars:
            break

    if not chosen_idxs:
        return blocks[0][:max_chars]

    chosen_idxs.sort()
    out = "\n...\n".join(blocks[i] for i in chosen_idxs)
    return out[:max_chars]


def _call_with_optional_kwargs(fn: Any, *args: Any, **kwargs: Any) -> Any:
    """Forward optional kwargs (`kb`, `query`) only when accepted by `fn` (preserves monkeypatch fakes)."""
    try:
        params = inspect.signature(fn).parameters
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        filtered = kwargs if has_var_kw else {k: v for k, v in kwargs.items() if k in params and v is not None}
    except (TypeError, ValueError):
        filtered = {}
    return fn(*args, **filtered)


class _StructuredHTMLParser(HTMLParser):
    """Strip nav/chrome/scripts and extract title, headings, code blocks, links, and main prose."""

    _SKIP_TAGS = frozenset({"script", "style", "noscript", "svg", "head", "nav", "footer", "aside", "template"})
    _VOID_TAGS = frozenset({"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr"})
    _BLOCK_TAGS = frozenset(
        {"p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "section", "article", "pre", "blockquote"}
    )

    def __init__(self, *, base_url: str = "") -> None:
        super().__init__(convert_charrefs=True)
        self._base_url = base_url
        self._skip_stack: list[str] = []
        self._in_title = False
        self._title_parts: list[str] = []
        self._heading_level = 0
        self._heading_parts: list[str] = []
        self._pre_depth = 0
        self._pre_parts: list[str] = []
        self._in_link = False
        self._link_href = ""
        self._link_parts: list[str] = []

        self.title: str = ""
        self.description: str = ""
        self.headings: list[dict[str, Any]] = []
        self.code_blocks: list[str] = []
        self.out_links: list[dict[str, str]] = []
        self._seen_links: set[str] = set()
        self.chunks: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        attr_map = dict(attrs)
        if t == "title":
            self._in_title = True
            return
        if t == "meta" and not self.description:
            mkey = (attr_map.get("name") or attr_map.get("property") or "").strip().lower()
            if mkey in ("description", "og:description", "twitter:description"):
                desc = " ".join((attr_map.get("content") or "").split())
                if desc:
                    self.description = desc[:600]
            return
        if t in self._SKIP_TAGS or attr_map.get("aria-hidden") == "true" or "hidden" in attr_map:
            if t not in self._VOID_TAGS:
                self._skip_stack.append(t)
            return
        if self._skip_stack:
            return
        if t in self._BLOCK_TAGS:
            self.chunks.append("\n")
        elif t in ("td", "th"):
            self.chunks.append(" | ")
        if t in ("h1", "h2", "h3") and len(self.headings) < 30:
            self._heading_level = int(t[1])
            self._heading_parts = []
        elif t == "pre":
            self._pre_depth += 1
            if self._pre_depth == 1:
                self._pre_parts = []
        elif t == "a" and len(self.out_links) < 25:
            href = (attr_map.get("href") or "").strip()
            if href and not href.startswith(("#", "javascript:", "mailto:")):
                self._in_link = True
                self._link_href = urljoin(self._base_url, href) if self._base_url else href
                self._link_parts = []

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t == "title":
            self._in_title = False
            candidate = " ".join("".join(self._title_parts).split())
            if candidate and not self.title:
                self.title = candidate[:200]
            return
        if self._skip_stack:
            if t in self._skip_stack:
                # Pop back to the matching skipped tag cleanly so mismatched HTML doesn't jam parsing.
                while self._skip_stack:
                    top = self._skip_stack.pop()
                    if top == t:
                        break
            return
        if t in ("h1", "h2", "h3") and self._heading_level == int(t[1]):
            text = " ".join("".join(self._heading_parts).split())
            if text:
                self.headings.append({"level": self._heading_level, "text": text[:160]})
                if self._heading_level == 1 and not self.title:
                    self.title = text[:200]
            self._heading_level = 0
            self._heading_parts = []
        elif t == "pre" and self._pre_depth > 0:
            self._pre_depth -= 1
            if self._pre_depth == 0:
                code = "".join(self._pre_parts).strip("\n")
                if code and len(self.code_blocks) < 12:
                    self.code_blocks.append(code[:1800])
                self._pre_parts = []
        elif t == "a" and self._in_link:
            self._in_link = False
            label = " ".join("".join(self._link_parts).split())[:100]
            href = self._link_href
            if href.startswith(("http://", "https://")) and href not in self._seen_links:
                self._seen_links.add(href)
                self.out_links.append({"text": label or href, "url": href})
            self._link_href = ""
            self._link_parts = []
        if t in self._BLOCK_TAGS:
            self.chunks.append("\n")
        elif t in ("td", "th"):
            self.chunks.append(" | ")

    def handle_data(self, data: str) -> None:
        if not data:
            return
        if self._in_title:
            self._title_parts.append(data)
            return
        if self._skip_stack:
            return
        if self._heading_level:
            self._heading_parts.append(data)
        if self._pre_depth > 0:
            self._pre_parts.append(data)
        if self._in_link:
            self._link_parts.append(data)
        self.chunks.append(data)

    def get_text(self) -> str:
        lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in "".join(self.chunks).splitlines()]
        text = "\n".join(ln for ln in lines if ln)
        return text or self.description


class _DDGLiteParser(HTMLParser):
    """Parse DuckDuckGo Lite HTML search results without headless browser overhead."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.results: list[dict[str, str]] = []
        self._in_link = False
        self._snippet_depth = 0
        self._cur_title: list[str] = []
        self._cur_href = ""
        self._cur_snippet: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        cls = attr_map.get("class") or ""
        t = tag.lower()
        if t == "a" and "result-link" in cls:
            self._in_link = True
            self._cur_href = attr_map.get("href") or ""
            self._cur_title = []
        elif self._snippet_depth > 0:
            if t == "td":
                self._snippet_depth += 1
        elif t == "td" and "result-snippet" in cls:
            self._snippet_depth = 1
            self._cur_snippet = []

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if self._in_link and t == "a":
            self._in_link = False
            title = " ".join("".join(self._cur_title).split())
            url = _unwrap_ddg_url(self._cur_href)
            if title and url:
                self.results.append({"source": "web", "title": title, "url": url, "snippet": ""})
            self._cur_title = []
            self._cur_href = ""
        elif self._snippet_depth > 0 and t == "td":
            self._snippet_depth -= 1
            if self._snippet_depth == 0:
                snippet = " ".join("".join(self._cur_snippet).split())
                if self.results and snippet and not self.results[-1]["snippet"]:
                    self.results[-1]["snippet"] = snippet
                self._cur_snippet = []

    def handle_data(self, data: str) -> None:
        if self._in_link:
            self._cur_title.append(data)
        elif self._snippet_depth > 0:
            self._cur_snippet.append(data)


def _unwrap_ddg_url(href: str) -> str:
    raw = html.unescape(href.strip())
    if raw.startswith("//"):
        raw = "https:" + raw
    parsed = urlparse(raw)
    if "duckduckgo.com" in parsed.netloc and parsed.path.startswith("/l/"):
        qs = parse_qs(parsed.query)
        if qs.get("uddg"):
            return unquote(qs["uddg"][0])
    return raw


def _unwrap_bing_news_url(href: str) -> str:
    raw = html.unescape(href.strip())
    parsed = urlparse(raw)
    if "bing.com" in parsed.netloc and "apiclick" in parsed.path:
        qs = parse_qs(parsed.query)
        if qs.get("url"):
            return unquote(qs["url"][0])
    return raw


def _parse_iso_date(raw_ts: str | None) -> str:
    """Normalize ISO-8601 or RFC-2822 timestamps into `YYYY-MM-DD`, or '' if unavailable."""
    s = (raw_ts or "").strip()
    if not s:
        return ""
    m = re.match(r"(\d{4}-\d{2}-\d{2})", s)
    if m:
        return m.group(1)
    try:
        dt = email.utils.parsedate_to_datetime(s)
        if dt is not None:
            return dt.strftime("%Y-%m-%d")
    except (TypeError, ValueError):
        pass
    return ""


def parse_ddg_lite(page_html: str, max_results: int = 6) -> list[dict[str, str]]:
    parser = _DDGLiteParser()
    parser.feed(page_html)
    return parser.results[:max_results]


def extract_structured_page(raw_html: str, *, base_url: str = "", max_chars: int = 12000) -> dict[str, Any]:
    """Extract clean structured metadata, headings, code blocks, links, and prose from HTML."""
    parser = _StructuredHTMLParser(base_url=base_url)
    parser.feed(raw_html)
    text = parser.get_text()
    truncated = len(text) > max_chars
    if truncated:
        text = text[:max_chars] + "\n... [truncated]"
    return {
        "title": parser.title,
        "headings": parser.headings,
        "code_blocks": parser.code_blocks,
        "out_links": parser.out_links,
        "main_text": text,
        "truncated": truncated,
    }


def extract_readable_text(raw_html: str, max_chars: int = 12000) -> str:
    """Return clean main prose text from HTML."""
    return str(extract_structured_page(raw_html, max_chars=max_chars)["main_text"])


def sanitize_search_query(raw: str) -> str:
    """Strip leading noise punctuation and collapse excessive whitespace."""
    cleaned = re.sub(r"^[\s,;:\-?!]+", "", raw or "")
    return re.sub(r"\s+", " ", cleaned).strip()


def _domain_of(url: str) -> str:
    try:
        return urlparse(url).netloc.lower().removeprefix("www.")
    except ValueError:
        return ""


def _strip_html_inline(text: str) -> str:
    return " ".join(re.sub(r"<[^>]+>", " ", html.unescape(text or "")).split())


def _resolve_category(query: str, explicit: str) -> str:
    norm = (explicit or "auto").strip().lower()
    if norm in ("models", "code", "news", "docs", "general"):
        return norm
    if _MODEL_QUERY_RE.search(query):
        return "models"
    if _CODE_QUERY_RE.search(query):
        return "code"
    if _FRESH_QUERY_RE.search(query):
        return "news"
    return "general"


async def _search_ddg_lite(client: httpx.AsyncClient, query: str, limit: int) -> list[dict[str, Any]]:
    try:
        resp = await client.get("https://lite.duckduckgo.com/lite/", params={"q": query})
        if resp.status_code == 200 and "result-link" in resp.text and "anomaly" not in resp.text.lower():
            return parse_ddg_lite(resp.text, max_results=limit)
    except httpx.HTTPError:
        pass
    return []


async def _search_bing_news_rss(client: httpx.AsyncClient, query: str, limit: int) -> list[dict[str, Any]]:
    try:
        resp = await client.get("https://www.bing.com/news/search", params={"q": query, "format": "rss"})
        if resp.status_code != 200 or "<item>" not in resp.text:
            return []
        root = ET.fromstring(resp.text)
        hits: list[dict[str, Any]] = []
        for item in root.findall("./channel/item"):
            title = " ".join((item.findtext("title") or "").split())
            url = _unwrap_bing_news_url(item.findtext("link") or "")
            pub = _parse_iso_date(item.findtext("pubDate"))
            desc = _strip_html_inline(item.findtext("description") or "")[:360]
            if title and url:
                hits.append(
                    {
                        "source": "news",
                        "title": title,
                        "url": url,
                        "snippet": f"[{pub}] {desc}".strip() if pub else desc,
                        "published_at": pub,
                    }
                )
            if len(hits) >= limit:
                break
        return hits
    except (httpx.HTTPError, ET.ParseError):
        return []


async def _search_google_news_rss(client: httpx.AsyncClient, query: str, limit: int) -> list[dict[str, Any]]:
    try:
        resp = await client.get(
            "https://news.google.com/rss/search",
            params={"q": query, "hl": "en-US", "gl": "US", "ceid": "US:en"},
        )
        if resp.status_code != 200 or "<item>" not in resp.text:
            return []
        root = ET.fromstring(resp.text)
        hits: list[dict[str, Any]] = []
        for item in root.findall("./channel/item"):
            title = " ".join((item.findtext("title") or "").split())
            url = (item.findtext("link") or "").strip()
            pub = _parse_iso_date(item.findtext("pubDate"))
            src_el = item.find("source")
            publisher = (src_el.text or "").strip() if src_el is not None else ""
            if title and url:
                prefix = f"[{pub} · {publisher}]" if (pub and publisher) else (f"[{pub}]" if pub else publisher)
                hits.append(
                    {
                        "source": "news",
                        "title": title,
                        "url": url,
                        "snippet": prefix,
                        "published_at": pub,
                    }
                )
            if len(hits) >= limit:
                break
        return hits
    except (httpx.HTTPError, ET.ParseError):
        return []


async def _search_hackernews(
    client: httpx.AsyncClient,
    query: str,
    limit: int,
    *,
    fresh: bool = False,
) -> list[dict[str, Any]]:
    endpoint = "https://hn.algolia.com/api/v1/search_by_date" if fresh else "https://hn.algolia.com/api/v1/search"
    try:
        resp = await client.get(endpoint, params={"query": query, "tags": "story", "hitsPerPage": str(limit)})
        if resp.status_code != 200:
            return []
        hits: list[dict[str, Any]] = []
        for item in resp.json().get("hits", []):
            title = str(item.get("title") or "").strip()
            obj_id = str(item.get("objectID") or "").strip()
            url = str(item.get("url") or "").strip() or (
                f"https://news.ycombinator.com/item?id={obj_id}" if obj_id else ""
            )
            pub = _parse_iso_date(str(item.get("created_at") or ""))
            pts = item.get("points") or 0
            cmt = item.get("num_comments") or 0
            if title and url:
                hits.append(
                    {
                        "source": "hackernews",
                        "title": title,
                        "url": url,
                        "snippet": f"[{pub}] points={pts} comments={cmt}",
                        "published_at": pub,
                    }
                )
        return hits
    except (httpx.HTTPError, ValueError):
        return []


def _format_hf_item(item: dict[str, Any]) -> dict[str, Any] | None:
    mid = str(item.get("id") or "").strip()
    if not mid:
        return None
    pub = _parse_iso_date(str(item.get("lastModified") or item.get("createdAt") or ""))
    likes = int(item.get("likes") or 0)
    downloads = int(item.get("downloads") or 0)
    pipe = str(item.get("pipeline_tag") or "").strip()
    tags = [str(t) for t in (item.get("tags") or []) if not str(t).startswith(("license:", "region:", "arxiv:"))][:6]
    tag_str = ", ".join(tags)
    return {
        "source": "huggingface",
        "title": mid,
        "url": f"https://huggingface.co/{mid}",
        "snippet": (
            f"[{pub}] {pipe or 'model'} | downloads={downloads:,} likes={likes}"
            + (f" | tags=[{tag_str}]" if tag_str else "")
        ),
        "published_at": pub,
        "downloads": downloads,
        "likes": likes,
    }


async def _search_huggingface(client: httpx.AsyncClient, query: str, limit: int) -> list[dict[str, Any]]:
    matched_specs: list[tuple[str, str]] = []
    for pat, stem, org in _HF_FAMILY_SPECS:
        if pat.search(query) and (stem, org) not in matched_specs:
            matched_specs.append((stem, org))

    # Extract standalone version tokens (e.g. "Gemma 3 4" -> ["3", "4"]) without catching sizes like "31B" or years "2026".
    versions: list[str] = []
    for ver in re.findall(r"(?<![A-Za-z0-9.])([1-9](?:\.\d+)?)(?![A-Za-z0-9.])", query):
        if ver not in versions:
            versions.append(ver)

    # Remove conversational filler and trailing punctuation so HF Hub search hits real models.
    search_terms = " ".join(_core_query_terms(query, limit=4)) or sanitize_search_query(query) or query
    req_specs: list[tuple[int, dict[str, str]]] = []
    seen_req_keys: set[tuple[tuple[str, str], ...]] = set()

    def _add_req(priority: int, params: dict[str, str]) -> None:
        key = tuple(sorted(params.items()))
        if key not in seen_req_keys:
            seen_req_keys.add(key)
            req_specs.append((priority, params))

    # Priority 0: Official org flagships by downloads (and per-version slices when query spans multiple generations).
    for stem, org in matched_specs[:2]:
        _add_req(0, {"author": org, "search": stem, "sort": "downloads", "direction": "-1", "limit": str(max(limit, 8))})
        if versions:
            sep = "-" if stem in {"gemma", "llama", "mistral", "phi", "glm"} else ""
            for ver in versions[:2]:
                _add_req(
                    0,
                    {
                        "author": org,
                        "search": f"{stem}{sep}{ver}",
                        "sort": "downloads",
                        "direction": "-1",
                        "limit": str(max(4, limit // 2 + 1)),
                    },
                )
        # Priority 1: Recent official releases in the family (scored later alongside downloads so tiny card edits lose).
        _add_req(1, {"author": org, "search": stem, "sort": "lastModified", "direction": "-1", "limit": str(limit)})
        if search_terms.lower() != stem:
            _add_req(2, {"search": stem, "sort": "downloads", "direction": "-1", "limit": str(limit)})

    # Priority 2: Broad keyword searches across the full Hub.
    _add_req(2, {"search": search_terms, "sort": "downloads", "direction": "-1", "limit": str(limit)})
    _add_req(2, {"search": search_terms, "sort": "lastModified", "direction": "-1", "limit": str(max(4, limit // 2))})

    req_specs.sort(key=lambda pair: pair[0])
    resps = await asyncio.gather(
        *(client.get("https://huggingface.co/api/models", params=p) for _prio, p in req_specs),
        return_exceptions=True,
    )
    ordered_raw: list[dict[str, Any]] = []
    for (_prio, p), resp in zip(req_specs, resps):
        if not isinstance(resp, BaseException) and resp.status_code == 200:
            try:
                cap = int(p.get("limit") or limit)
                ordered_raw.extend(resp.json()[:cap])
            except ValueError:
                pass

    hits: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for item in ordered_raw:
        if not isinstance(item, dict):
            continue
        formatted = _format_hf_item(item)
        if formatted and formatted["url"] not in seen_ids:
            seen_ids.add(formatted["url"])
            hits.append(formatted)
    return hits[: max(limit * 2, 10)]


async def _search_wikipedia_extracts(client: httpx.AsyncClient, query: str, limit: int) -> list[dict[str, Any]]:
    try:
        resp = await client.get(
            "https://en.wikipedia.org/w/api.php",
            params={
                "action": "query",
                "generator": "search",
                "gsrsearch": query,
                "gsrlimit": str(limit),
                "prop": "extracts|info",
                "exintro": "1",
                "explaintext": "1",
                "exchars": "500",
                "inprop": "url",
                "format": "json",
            },
        )
        if resp.status_code != 200:
            return []
        pages = sorted((resp.json().get("query") or {}).get("pages", {}).values(), key=lambda p: int(p.get("index", 99)))
        hits: list[dict[str, Any]] = []
        for p in pages:
            title = str(p.get("title") or "").strip()
            url = str(p.get("fullurl") or "").strip()
            extract = " ".join(str(p.get("extract") or "").split())
            if title and url:
                hits.append(
                    {
                        "source": "wikipedia",
                        "title": title,
                        "url": url,
                        "snippet": extract,
                        "published_at": "",
                    }
                )
        return hits
    except (httpx.HTTPError, ValueError):
        return []


async def _search_dev_apis(client: httpx.AsyncClient, query: str) -> list[dict[str, Any]]:
    async def _se() -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        try:
            se = await client.get(
                "https://api.stackexchange.com/2.3/search/advanced",
                params={"order": "desc", "sort": "relevance", "q": query, "site": "stackoverflow", "pagesize": "3"},
            )
            if se.status_code == 200:
                for item in se.json().get("items", []):
                    title = html.unescape(str(item.get("title") or "")).strip()
                    url = str(item.get("link") or "").strip()
                    if title and url:
                        tags = ", ".join(item.get("tags") or [])
                        out.append(
                            {
                                "source": "stackoverflow",
                                "title": title,
                                "url": url,
                                "snippet": f"score={item.get('score', 0)} answered={item.get('is_answered', False)} tags=[{tags}]",
                                "published_at": "",
                            }
                        )
        except (httpx.HTTPError, ValueError):
            pass
        return out

    async def _gh() -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        # Strip conversational filler words so GitHub search hits real starred repos rather than 0-star SEO spam.
        core_terms = " ".join(_core_query_terms(query, limit=4)) or query
        try:
            gh = await client.get(
                "https://api.github.com/search/repositories",
                params={"q": f"{core_terms} stars:>3", "sort": "stars", "order": "desc", "per_page": "4"},
            )
            if gh.status_code == 200:
                for item in gh.json().get("items", []):
                    name = str(item.get("full_name") or "").strip()
                    url = str(item.get("html_url") or "").strip()
                    desc = str(item.get("description") or "").strip()
                    pub = _parse_iso_date(str(item.get("pushed_at") or item.get("updated_at") or ""))
                    if name and url:
                        out.append(
                            {
                                "source": "github",
                                "title": name,
                                "url": url,
                                "snippet": f"[{pub}] {desc} (stars={item.get('stargazers_count', 0)})".strip(),
                                "published_at": pub,
                            }
                        )
        except (httpx.HTTPError, ValueError):
            pass
        return out

    se_hits, gh_hits = await asyncio.gather(_se(), _gh())
    return se_hits + gh_hits


def _score_hit(
    hit: dict[str, Any],
    terms: list[str],
    preferred_domains: tuple[str, ...],
    *,
    category: str,
    want_fresh: bool,
) -> float:
    title = str(hit.get("title") or "").lower()
    snippet = str(hit.get("snippet") or "").lower()
    src = str(hit.get("source") or "web")
    pub = str(hit.get("published_at") or "")
    domain = str(hit.get("domain") or _domain_of(str(hit.get("url") or "")))

    source_priors = {
        "searxng": 2.4,
        "web": 2.0,
        "huggingface": 4.2 if category == "models" else 1.4,
        "github": 3.0 if category in ("code", "docs") else (2.0 if category == "models" else 1.5),
        "stackoverflow": 2.9 if category in ("code", "docs") else 1.1,
        "news": 2.6 if (want_fresh or category == "news") else (2.4 if category == "models" else 0.7),
        "hackernews": 2.1 if (want_fresh or category in ("models", "code", "news")) else 1.4,
        "wikipedia": 0.4 if (want_fresh or category == "models") else 1.3,
    }
    score = source_priors.get(src, 1.0)

    hf_downloads: int | None = None
    if src == "huggingface":
        if "downloads" in hit and hit.get("downloads") is not None:
            hf_downloads = max(0, int(hit["downloads"]))
        elif m_dl := re.search(r"downloads=([0-9,]+)", snippet):
            hf_downloads = int(m_dl.group(1).replace(",", ""))
        if hf_downloads is not None:
            # Reward real adoption so multi-million-download flagships beat ~80-download repo metadata edits.
            score += round(0.40 * math.log10(hf_downloads + 1), 2)

    for term in terms:
        if term in title:
            score += 1.0
        if term in snippet:
            score += 0.45

    if pub:
        # Gate HF's current-month recency bonus on meaningful adoption (>=500 downloads) so card edits don't spike.
        allow_fresh_boost = src != "huggingface" or hf_downloads is None or hf_downloads >= 500
        score += 0.6 if allow_fresh_boost else 0.15
        if want_fresh and allow_fresh_boost:
            if pub >= time.strftime("%Y-%m"):
                score += 1.8
            elif pub >= time.strftime("%Y-"):
                score += 0.9

    if preferred_domains and any(domain == d or domain.endswith("." + d) for d in preferred_domains):
        score += 3.0
    return round(score, 2)


async def web_search(
    query: str,
    *,
    max_results: int = 8,
    category: str = "auto",
    domains: list[str] | tuple[str, ...] | None = None,
    kb: Any = None,
    use_cache: bool = True,
) -> list[dict[str, Any]]:
    """Run intent-routed live search across News RSS, HuggingFace, GitHub, HN, StackOverflow, and Wikipedia."""
    clean_q = sanitize_search_query(query)
    if not clean_q:
        return []

    eff_cat = _resolve_category(clean_q, category)
    want_fresh = eff_cat in ("news", "models") or bool(_FRESH_QUERY_RE.search(clean_q))
    clean_domains = tuple(d.strip().lower().removeprefix("www.") for d in (domains or ()) if d and d.strip())
    cache_key = (clean_q.lower(), max_results, eff_cat, clean_domains)
    sql_key = f"{eff_cat}|{max_results}|{','.join(clean_domains)}|{clean_q.lower()}"
    now = time.monotonic()
    if use_cache:
        cached = _SEARCH_CACHE.get(cache_key)
        if cached and (now - cached[0]) < _SEARCH_CACHE_TTL_S:
            return [dict(item) for item in cached[1]]
        if kb is not None and hasattr(kb, "get_web_search_cache"):
            try:
                sql_hits = kb.get_web_search_cache(sql_key)
                if sql_hits:
                    _SEARCH_CACHE[cache_key] = (now, sql_hits)
                    return [dict(item) for item in sql_hits]
            except Exception:
                pass

    search_q = clean_q
    if clean_domains:
        site_expr = " OR ".join(f"site:{d}" for d in clean_domains[:3])
        search_q = f"{clean_q} ({site_expr})"

    headers = {"User-Agent": _USER_AGENT}
    timeout = httpx.Timeout(connect=6.0, read=12.0, write=8.0, pool=8.0)

    async with httpx.AsyncClient(follow_redirects=True, timeout=timeout, headers=headers) as client:
        searx = os.environ.get("SEARXNG_URL", "").strip()
        if searx:
            try:
                sr = await client.get(f"{searx.rstrip('/')}/search", params={"q": search_q, "format": "json"})
                if sr.status_code == 200:
                    custom = [
                        {
                            "source": "searxng",
                            "domain": _domain_of(str(it.get("url") or "")),
                            "title": str(it.get("title") or ""),
                            "url": str(it.get("url") or ""),
                            "snippet": str(it.get("content") or ""),
                            "published_at": _parse_iso_date(str(it.get("publishedDate") or "")),
                        }
                        for it in sr.json().get("results", [])[:max_results]
                        if it.get("url")
                    ]
                    if custom:
                        _SEARCH_CACHE[cache_key] = (now, custom)
                        return [dict(item) for item in custom]
            except (httpx.HTTPError, ValueError):
                pass

        tasks: list[Any] = [
            _search_hackernews(client, clean_q, 4, fresh=want_fresh),
            _search_wikipedia_extracts(client, clean_q, 2),
        ]
        if want_fresh or eff_cat not in ("code", "docs"):
            tasks.append(_search_bing_news_rss(client, search_q, max(4, max_results)))
        if want_fresh or eff_cat in ("news", "general", "docs"):
            tasks.append(_search_google_news_rss(client, search_q, 4))
            tasks.append(_search_ddg_lite(client, search_q, max(4, max_results)))
        if eff_cat == "models":
            tasks.append(_search_huggingface(client, clean_q, max(5, max_results // 2 + 2)))
            tasks.append(_search_dev_apis(client, clean_q))
        elif eff_cat in ("code", "docs"):
            tasks.append(_search_dev_apis(client, clean_q))

        batches = await asyncio.gather(*tasks, return_exceptions=True)

        raw_hits: list[dict[str, Any]] = []
        for b in batches:
            if isinstance(b, list):
                raw_hits.extend(b)

        # Fallback to general web search if specialized code/docs APIs returned sparse hits (e.g. hardware specs).
        if len(raw_hits) < 2 and eff_cat in ("code", "docs"):
            fb_batches = await asyncio.gather(
                _search_ddg_lite(client, search_q, max(4, max_results)),
                _search_bing_news_rss(client, search_q, max(4, max_results)),
                return_exceptions=True,
            )
            for b in fb_batches:
                if isinstance(b, list):
                    raw_hits.extend(b)

        terms = _core_query_terms(clean_q, limit=8)
        # Prefer direct publisher / API URLs over Google News RSS opaque redirect blobs on duplicate headlines.
        ordered_hits = sorted(
            raw_hits,
            key=lambda e: 1 if "news.google.com/rss/articles/" in str(e.get("url") or "") else 0,
        )
        deduped: list[dict[str, Any]] = []
        seen_urls: set[str] = set()
        seen_titles: set[str] = set()
        for entry in ordered_hits:
            u = str(entry.get("url") or "").strip()
            if not u or u in seen_urls:
                continue
            tkey = _title_dedup_key(str(entry.get("title") or ""))
            if len(tkey) >= 24 and tkey in seen_titles:
                continue
            dom = _domain_of(u)
            if clean_domains and not any(dom == d or dom.endswith("." + d) for d in clean_domains):
                continue
            seen_urls.add(u)
            if len(tkey) >= 24:
                seen_titles.add(tkey)
            enriched = dict(entry)
            enriched["domain"] = dom
            enriched.setdefault("published_at", "")
            enriched["score"] = _score_hit(
                enriched, terms, clean_domains, category=eff_cat, want_fresh=want_fresh
            )
            deduped.append(enriched)

        deduped.sort(key=lambda h: float(h.get("score", 0.0)), reverse=True)
        # Keep top ranking while preventing one backend (e.g. 6 news or 6 HF repos) from crowding out diverse evidence.
        per_source_cap = max(2, (max_results + 1) // 2) if max_results >= 3 and len({h.get("source") for h in deduped}) > 1 else max_results
        final_hits: list[dict[str, Any]] = []
        src_counts: dict[str, int] = {}
        picked_urls: set[str] = set()
        for item in deduped:
            src = str(item.get("source") or "web")
            if src_counts.get(src, 0) < per_source_cap:
                final_hits.append(item)
                src_counts[src] = src_counts.get(src, 0) + 1
                picked_urls.add(str(item.get("url") or ""))
                if len(final_hits) >= max_results:
                    break
        if len(final_hits) < max_results:
            for item in deduped:
                u = str(item.get("url") or "")
                if u not in picked_urls:
                    final_hits.append(item)
                    picked_urls.add(u)
                    if len(final_hits) >= max_results:
                        break
        for rank, item in enumerate(final_hits, 1):
            item["rank"] = rank
        if use_cache and final_hits:
            _SEARCH_CACHE[cache_key] = (now, final_hits)
            if kb is not None and hasattr(kb, "put_web_search_cache"):
                try:
                    ttl = 900.0 if want_fresh else 1800.0
                    kb.put_web_search_cache(sql_key, final_hits, ttl_s=ttl)
                except Exception:
                    pass
        return [dict(item) for item in final_hits]


async def web_search_structured(
    query: str,
    *,
    max_results: int = 8,
    category: str = "auto",
    domains: list[str] | tuple[str, ...] | None = None,
    kb: Any = None,
) -> dict[str, Any]:
    """Return structured JSON payload with current date context for `web_search` consumers."""
    clean_q = sanitize_search_query(query)
    eff_cat = _resolve_category(clean_q, category) if clean_q else (category or "auto").strip().lower()
    hits = await _call_with_optional_kwargs(
        web_search,
        query,
        max_results=max_results,
        category=category,
        domains=domains,
        kb=kb,
    )
    return {
        "today": time.strftime("%Y-%m-%d"),
        "query": query,
        "sanitized_query": clean_q,
        "category": eff_cat,
        "domains_filter": list(domains or ()),
        "result_count": len(hits),
        "sources": sorted({str(h.get("source") or "web") for h in hits}),
        "results": hits,
    }


async def _fetch_huggingface_model_card(client: httpx.AsyncClient, repo_id: str, max_chars: int) -> dict[str, Any] | None:
    """Fetch structured HF model API metadata + raw README card instead of heavy SPA HTML."""
    api_url = f"https://huggingface.co/api/models/{repo_id}"
    readme_url = f"https://huggingface.co/{repo_id}/raw/main/README.md"
    api_resp, readme_resp = await asyncio.gather(
        client.get(api_url),
        client.get(readme_url),
        return_exceptions=True,
    )
    if isinstance(api_resp, BaseException) or api_resp.status_code != 200:
        return None
    meta = api_resp.json()
    card_md = readme_resp.text if not isinstance(readme_resp, BaseException) and readme_resp.status_code == 200 else ""
    siblings = [str(s.get("rfilename") or "") for s in (meta.get("siblings") or []) if s.get("rfilename")][:30]
    info_header = {
        "id": meta.get("id"),
        "author": meta.get("author"),
        "lastModified": meta.get("lastModified"),
        "downloads": meta.get("downloads"),
        "likes": meta.get("likes"),
        "pipeline_tag": meta.get("pipeline_tag"),
        "tags": (meta.get("tags") or [])[:15],
        "files_sample": siblings,
    }
    body = f"METADATA:\n{json.dumps(info_header, indent=2)}\n\nMODEL CARD README:\n{card_md}".strip()
    truncated = len(body) > max_chars
    if truncated:
        body = body[:max_chars] + "\n... [truncated]"
    return {
        "url": f"https://huggingface.co/{repo_id}",
        "domain": "huggingface.co",
        "status_code": 200,
        "content_type": "application/json+markdown",
        "title": str(meta.get("id") or repo_id),
        "headings": [],
        "code_blocks": [],
        "out_links": [],
        "content": body,
        "truncated": truncated,
        "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }


def find_obscura_binary() -> Path | None:
    """Locate the unmodified upstream `obscura` binary (env override -> vendor/obscura -> PATH)."""
    env_bin = os.environ.get("BAYMAX_OBSCURA_BIN", "").strip()
    if env_bin:
        p = Path(env_bin).expanduser()
        if p.is_file():
            return p.resolve()
    vendored = Path(__file__).resolve().parents[2] / "vendor" / "obscura" / "obscura"
    if vendored.is_file():
        return vendored
    on_path = shutil.which("obscura")
    return Path(on_path) if on_path else None


async def fetch_with_obscura(
    url: str,
    *,
    max_chars: int = 12000,
    timeout_s: int = 20,
) -> dict[str, Any] | None:
    """Render a JS-driven public page via unmodified `obscura` (`--dump markdown`) and exit immediately.

    Strictly omits `--stealth`, `--allow-private-network`, and cookie dumping.
    If the rendered output hits an anti-bot/CAPTCHA challenge, returns `blocked_challenge=True`
    immediately without attempting any bypass.
    """
    ob_bin = find_obscura_binary()
    if ob_bin is None or not url.startswith(("http://", "https://")):
        return None
    dom = _domain_of(url)
    eff_timeout = max(5, min(45, int(timeout_s)))
    proc: asyncio.subprocess.Process | None = None

    async def _kill_group(p: asyncio.subprocess.Process | None) -> None:
        if p is None or p.returncode is not None:
            return
        try:
            os.killpg(os.getpgid(p.pid), signal.SIGKILL)
        except (ProcessLookupError, PermissionError, OSError):
            with contextlib.suppress(ProcessLookupError, OSError):
                p.kill()
        with contextlib.suppress(Exception):
            await p.wait()

    try:
        proc = await asyncio.create_subprocess_exec(
            str(ob_bin),
            "fetch",
            url,
            "--dump",
            "markdown",
            "--timeout",
            str(eff_timeout),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=True,
        )
        stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=float(eff_timeout) + 5.0)
    except asyncio.CancelledError:
        await _kill_group(proc)
        raise
    except asyncio.TimeoutError:
        await _kill_group(proc)
        return None
    except (OSError, ValueError):
        return None

    md = stdout_b.decode("utf-8", errors="replace").strip()
    err_txt = stderr_b.decode("utf-8", errors="replace").strip()
    title = ""
    for ln in err_txt.splitlines():
        if "Page loaded:" in ln and ' - "' in ln:
            title = ln.split(' - "', 1)[1].rstrip('"').strip()
            break
    if not title:
        for ln in md.splitlines():
            if ln.startswith("# "):
                title = ln[2:].strip()[:180]
                break

    if _BLOCKED_BODY_RE.search(f"{title}\n{md[:420]}"):
        return {
            "url": url,
            "domain": dom,
            "status_code": 403,
            "content_type": "text/markdown",
            "title": title,
            "headings": [],
            "code_blocks": [],
            "out_links": [],
            "content": "",
            "truncated": False,
            "usable": False,
            "blocked_challenge": True,
            "engine": "obscura",
            "scrape_warning": (
                "BLOCKED_CHALLENGE: anti-bot or verification gate detected — do NOT retry or bypass; "
                "inform the user or use another public source."
            ),
            "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }

    if proc.returncode != 0 or not md:
        return None

    headings = [
        {"level": len(m.group(1)), "text": m.group(2).strip()[:120]}
        for m in re.finditer(r"^(#{1,4})\s+(.+)$", md, re.MULTILINE)
    ][:20]
    truncated = len(md) > max_chars
    body = md[:max_chars] + ("\n... [truncated]" if truncated else "")
    res: dict[str, Any] = {
        "url": url,
        "domain": dom,
        "status_code": 200,
        "content_type": "text/markdown",
        "title": title,
        "headings": headings,
        "code_blocks": [],
        "out_links": [],
        "content": body,
        "truncated": truncated,
        "engine": "obscura",
        "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    usable_ob, bad_ob = _is_usable_fetch_result(res)
    res["usable"] = bool(usable_ob)
    if not usable_ob:
        res["scrape_warning"] = (
            f"SCRAPE_EMPTY ({bad_ob}): DO NOT infer specs, ports, prices, or dates from the title/URL alone."
        )
    return res


async def fetch_url(
    url: str,
    *,
    max_chars: int = 12000,
    kb: Any = None,
    query: str = "",
    use_cache: bool = True,
) -> dict[str, Any]:
    """Fetch a URL (or cached `ref:web:*`) and extract structured metadata, tables, code blocks, and passages."""
    target = url.strip()
    if target.startswith("ref:web:") and kb is not None and hasattr(kb, "resolve_web_ref"):
        resolved = kb.resolve_web_ref(target)
        if not resolved:
            return {
                "url": target,
                "domain": "",
                "status_code": 404,
                "content_type": "text/plain",
                "title": "",
                "headings": [],
                "code_blocks": [],
                "out_links": [],
                "content": f"Unresolved cached web reference: {target}",
                "truncated": False,
                "error": "unresolved ref",
            }
        target = resolved
    if not target.startswith(("http://", "https://")):
        target = "https://" + target

    if use_cache and kb is not None and hasattr(kb, "get_web_page_cache"):
        try:
            cached_page = kb.get_web_page_cache(target)
            if cached_page is not None:
                out_cached = dict(cached_page)
                if "usable" not in out_cached:
                    c_ok, _ = _is_usable_fetch_result(out_cached)
                    out_cached["usable"] = bool(c_ok and not out_cached.get("blocked_challenge"))
                raw_cached = str(out_cached.get("content") or "")
                if query and out_cached.get("usable"):
                    out_cached["content"] = extract_relevant_passages(raw_cached, query, max_chars=max_chars)
                elif len(raw_cached) > max_chars:
                    out_cached["content"] = raw_cached[:max_chars] + "\n... [truncated]"
                    out_cached["truncated"] = True
                out_cached["cached"] = True
                return out_cached
        except Exception:
            pass

    fetch_cap = max(max_chars, 24000) if (query or kb is not None) else max_chars
    headers = {"User-Agent": _USER_AGENT}
    timeout = httpx.Timeout(connect=10.0, read=20.0, write=10.0, pool=10.0)
    async with httpx.AsyncClient(follow_redirects=True, timeout=timeout, headers=headers) as client:
        parsed = urlparse(target)
        hf_match = re.fullmatch(r"/([A-Za-z0-9._-]+/[A-Za-z0-9._-]+)", parsed.path)
        if parsed.netloc.lower().removeprefix("www.") == "huggingface.co" and hf_match:
            hf_card = await _fetch_huggingface_model_card(client, hf_match.group(1), fetch_cap)
            if hf_card is not None:
                if use_cache and kb is not None and hasattr(kb, "put_web_page_cache"):
                    try:
                        kb.put_web_page_cache(target, hf_card)
                        kb.index_web_page(hf_card.get("url") or target, str(hf_card.get("title") or ""), str(hf_card.get("content") or ""))
                    except Exception:
                        pass
                if query:
                    hf_card = dict(hf_card)
                    hf_card["content"] = extract_relevant_passages(str(hf_card.get("content") or ""), query, max_chars=max_chars)
                elif len(str(hf_card.get("content") or "")) > max_chars:
                    hf_card = dict(hf_card)
                    hf_card["content"] = str(hf_card["content"])[:max_chars] + "\n... [truncated]"
                    hf_card["truncated"] = True
                return hf_card

        resp = await client.get(target)
        ctype = resp.headers.get("content-type", "")
        raw_text = resp.text
        final_url = str(resp.url)
        dom = _domain_of(final_url)

        title = ""
        headings: list[dict[str, Any]] = []
        code_blocks: list[str] = []
        out_links: list[dict[str, str]] = []
        truncated = False
        parsed_json: Any = None

        if "json" in ctype.lower():
            try:
                parsed_json = resp.json()
                formatted = json.dumps(parsed_json, indent=2, ensure_ascii=False)
            except ValueError:
                formatted = raw_text
            truncated = len(formatted) > fetch_cap
            body = formatted[:fetch_cap] + ("\n... [truncated]" if truncated else "")
        elif "html" in ctype.lower() or "<html" in raw_text[:400].lower():
            page = extract_structured_page(raw_text, base_url=final_url, max_chars=fetch_cap)
            title = page["title"]
            headings = page["headings"]
            code_blocks = page["code_blocks"]
            out_links = page["out_links"]
            body = page["main_text"]
            truncated = bool(page["truncated"])
        else:
            truncated = len(raw_text) > fetch_cap
            body = raw_text[:fetch_cap] + ("\n... [truncated]" if truncated else "")

        result: dict[str, Any] = {
            "url": final_url,
            "domain": dom,
            "status_code": resp.status_code,
            "content_type": ctype,
            "title": title,
            "headings": headings,
            "code_blocks": code_blocks,
            "out_links": out_links,
            "content": body,
            "truncated": truncated,
            "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        if parsed_json is not None and len(body) <= fetch_cap:
            result["json_data"] = parsed_json

        usable_now, bad_why = _is_usable_fetch_result(result)
        is_blocked = bool(
            resp.status_code == 403
            or _BLOCKED_BODY_RE.search(f"{title}\n{body[:360]}")
        )
        is_thin_html_shell = (
            resp.status_code == 200
            and not parsed_json
            and ("html" in ctype.lower() or "<html" in raw_text[:400].lower())
            and not is_blocked
            and not code_blocks
            and not (len(body.strip()) >= 40 and "|" in body)
            and len(body.strip()) < 220
            and ("<script" in raw_text.lower() or len(body.strip()) < 12)
        )
        if is_thin_html_shell and os.environ.get("BAYMAX_OBSCURA", "1") != "0":
            ob_res = await fetch_with_obscura(final_url, max_chars=fetch_cap)
            if ob_res is not None:
                if ob_res.get("blocked_challenge") or len(str(ob_res.get("content") or "").strip()) > len(body.strip()):
                    result = ob_res
                    body = str(result.get("content") or "")
                    title = str(result.get("title") or title)
                    usable_now, bad_why = _is_usable_fetch_result(result)
                    is_blocked = bool(result.get("blocked_challenge"))
        result["usable"] = bool(usable_now)
        if is_blocked:
            result["blocked_challenge"] = True
            result["scrape_warning"] = (
                "BLOCKED_CHALLENGE: anti-bot or verification gate detected — do NOT retry or bypass; "
                "inform the user or use another public source."
            )
        elif not usable_now:
            result["scrape_warning"] = (
                f"SCRAPE_EMPTY ({bad_why}): DO NOT infer specs, ports, prices, or dates from the title/URL alone — "
                "try another source or state explicitly that it could not be verified."
            )
        if use_cache and kb is not None:
            try:
                if usable_now:
                    kb.put_web_page_cache(final_url, result, ttl_s=86400.0)
                    if final_url.rstrip("/") != target.rstrip("/"):
                        kb.put_web_page_cache(target, result, ttl_s=86400.0)
                    kb.index_web_page(final_url, title, body)
                elif hasattr(kb, "put_web_page_cache"):
                    # Short 10-min negative cache so repeated searches skip known 403/empty pages immediately.
                    neg = {
                        "url": str(result.get("url") or final_url),
                        "domain": str(result.get("domain") or dom),
                        "status_code": int(result.get("status_code") or resp.status_code),
                        "title": title,
                        "content": body[:200],
                        "headings": [],
                        "code_blocks": [],
                        "out_links": [],
                        "truncated": False,
                        "usable": False,
                        "blocked_challenge": bool(is_blocked),
                        "scrape_warning": str(result.get("scrape_warning") or ""),
                        "engine": str(result.get("engine") or "httpx"),
                    }
                    kb.put_web_page_cache(final_url, neg, ttl_s=600.0, allow_error=True)
                    if final_url.rstrip("/") != target.rstrip("/"):
                        kb.put_web_page_cache(target, neg, ttl_s=600.0, allow_error=True)
            except Exception:
                pass

        if query and not parsed_json:
            result = dict(result)
            result["content"] = extract_relevant_passages(body, query, max_chars=max_chars)
        elif len(body) > max_chars:
            result = dict(result)
            result["content"] = body[:max_chars] + "\n... [truncated]"
            result["truncated"] = True
        return result


async def web_research(
    query: str,
    *,
    max_sources: int = 2,
    category: str = "auto",
    domains: list[str] | tuple[str, ...] | None = None,
    max_chars_per_source: int = 1400,
    kb: Any = None,
) -> dict[str, Any]:
    """Multi-hop search + parallel fetch with 403/empty fallback, SQLite caching, and BM25 passage extraction."""
    search_payload = await _call_with_optional_kwargs(
        web_search_structured,
        query,
        max_results=max(8, max_sources * 4),
        category=category,
        domains=domains,
        kb=kb,
    )
    hits = search_payload["results"]
    direct_hits = [h for h in hits if not is_opaque_redirect_url(str(h.get("url") or ""))]
    opaque_hits = [h for h in hits if is_opaque_redirect_url(str(h.get("url") or ""))]
    ordered_hits = direct_hits + opaque_hits if direct_hits else hits

    # Build domain- and source-diverse candidate queue so blocked/403 pages fall back seamlessly.
    queue: list[dict[str, Any]] = []
    seen_sources: set[str] = set()
    seen_domains: set[str] = set()
    seen_urls: set[str] = set()
    for h in ordered_hits:
        src = str(h.get("source") or "")
        dom = str(h.get("domain") or "")
        u = str(h.get("url") or "")
        if u and u not in seen_urls and src not in seen_sources and dom not in seen_domains:
            seen_sources.add(src)
            seen_domains.add(dom)
            seen_urls.add(u)
            queue.append(h)
    for h in ordered_hits:
        dom = str(h.get("domain") or "")
        u = str(h.get("url") or "")
        if u and u not in seen_urls and dom not in seen_domains:
            seen_domains.add(dom)
            seen_urls.add(u)
            queue.append(h)
    for h in ordered_hits:
        u = str(h.get("url") or "")
        if u and u not in seen_urls:
            seen_urls.add(u)
            queue.append(h)

    sources: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    succeeded = 0
    failed = 0
    skipped_blocked = 0
    cached_pages = 0
    cursor = 0
    max_attempts = min(len(queue), max(max_sources * 3, 6))
    fetch_budget = max(max_chars_per_source, 24000) if kb is not None else max(max_chars_per_source, 16000)

    while succeeded < max_sources and cursor < max_attempts:
        need = max_sources - succeeded
        wave = queue[cursor : min(max_attempts, cursor + max(1, need))]
        cursor += len(wave)
        fetched_raw = await asyncio.gather(
            *(
                _call_with_optional_kwargs(
                    fetch_url,
                    item["url"],
                    max_chars=fetch_budget,
                    kb=kb,
                    query=query,
                )
                for item in wave
            ),
            return_exceptions=True,
        )
        for hit, res in zip(wave, fetched_raw):
            if isinstance(res, BaseException):
                failed += 1
                failures.append(
                    {
                        "source": hit.get("source"),
                        "domain": hit.get("domain"),
                        "url": shorten_redirect_url(str(hit.get("url") or ""), title=str(hit.get("title") or ""), domain=str(hit.get("domain") or ""), kb=kb),
                        "title": hit.get("title", ""),
                        "error": str(res)[:120],
                    }
                )
                continue
            usable, bad_reason = _is_usable_fetch_result(res)
            if not usable:
                failed += 1
                skipped_blocked += 1
                failures.append(
                    {
                        "source": hit.get("source"),
                        "domain": res.get("domain") or hit.get("domain"),
                        "url": shorten_redirect_url(str(res.get("url") or hit.get("url") or ""), title=str(hit.get("title") or ""), domain=str(res.get("domain") or ""), kb=kb),
                        "title": hit.get("title", ""),
                        "error": bad_reason,
                    }
                )
                continue
            succeeded += 1
            if res.get("cached"):
                cached_pages += 1
            raw_title = str(res.get("title") or "").strip()
            hit_title = str(hit.get("title") or "").strip()
            clean_title = (
                raw_title
                if (len(raw_title) > 8 and raw_title.lower() not in {"msn", "loading", "just a moment..."})
                else (hit_title or raw_title)
            )
            raw_excerpt = str(res.get("content") or "").strip()
            focused = extract_relevant_passages(raw_excerpt, query, max_chars=max_chars_per_source)
            hit_snippet = str(hit.get("snippet") or "").strip()
            clean_excerpt = focused if (len(focused) >= 60 or not hit_snippet) else hit_snippet
            final_u = str(res.get("url") or hit.get("url") or "")
            dom_s = str(res.get("domain") or hit.get("domain") or "")
            entry_out: dict[str, Any] = {
                "source": hit.get("source"),
                "domain": dom_s,
                "url": shorten_redirect_url(final_u, title=clean_title, domain=dom_s, kb=kb),
                "title": clean_title,
                "excerpt": clean_excerpt,
            }
            if hit.get("published_at"):
                entry_out["published_at"] = hit["published_at"]
            if res.get("headings"):
                entry_out["headings"] = [
                    h["text"] if isinstance(h, dict) else h for h in res["headings"][:4]
                ]
            if res.get("cached"):
                entry_out["cached"] = True
            sources.append(entry_out)

    final_sources = sources if sources else failures[:max_sources]
    return {
        "today": time.strftime("%Y-%m-%d"),
        "query": search_payload["sanitized_query"],
        "category": search_payload["category"],
        "fetched": succeeded + failed,
        "succeeded": succeeded,
        "failed": failed,
        "skipped_blocked": skipped_blocked,
        "cached_pages": cached_pages,
        "sources": final_sources,
    }


def _env_auth_headers_for_url(url: str, explicit_headers: dict[str, str] | None = None) -> dict[str, str]:
    """Attach HF_TOKEN or GITHUB_TOKEN strictly for their official hosts when not already provided."""
    merged = {str(k): str(v) for k, v in (explicit_headers or {}).items()}
    has_auth = any(k.lower() == "authorization" for k in merged)
    if not has_auth:
        dom = _domain_of(url)
        if dom == "huggingface.co" or dom.endswith(".huggingface.co"):
            tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or ""
            if tok.strip():
                merged["Authorization"] = f"Bearer {tok.strip()}"
        elif dom == "api.github.com" or dom == "github.com":
            tok = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN") or ""
            if tok.strip():
                merged["Authorization"] = f"Bearer {tok.strip()}"
    return merged


async def hf_inspect_repo(
    repo_id: str,
    *,
    revision: str = "main",
    pattern: str = "",
    limit: int = 30,
) -> dict[str, Any]:
    """Inspect a HuggingFace model repo via `/api/models/<repo>?blobs=true` (sizes, quants, SHA256)."""
    clean_id = repo_id.strip().strip("/")
    if not re.match(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$", clean_id):
        raise ValueError(f"Invalid HuggingFace repo_id {repo_id!r}; expected 'owner/repo'.")
    rev = revision.strip() or "main"
    api_url = f"https://huggingface.co/api/models/{clean_id}"
    headers = {"User-Agent": _USER_AGENT, **_env_auth_headers_for_url(api_url)}
    timeout = httpx.Timeout(connect=6.0, read=15.0, write=8.0, pool=8.0)

    async with httpx.AsyncClient(follow_redirects=True, timeout=timeout, headers=headers) as client:
        resp = await client.get(api_url, params={"blobs": "true"})
        if resp.status_code >= 400:
            return {
                "ok": False,
                "repo_id": clean_id,
                "status_code": resp.status_code,
                "error": f"HTTP {resp.status_code} from HuggingFace API",
            }
        data = resp.json()

    pat_l = pattern.strip().lower()
    files: list[dict[str, Any]] = []
    for item in data.get("siblings") or []:
        if not isinstance(item, dict):
            continue
        rfn = str(item.get("rfilename") or "").strip()
        if not rfn:
            continue
        if pat_l and pat_l not in rfn.lower():
            continue
        size = int(item.get("size") or 0)
        lfs = item.get("lfs") if isinstance(item.get("lfs"), dict) else {}
        sha256 = str((lfs or {}).get("sha256") or "")
        files.append(
            {
                "filename": rfn,
                "size": size,
                "size_mb": round(size / (1024 * 1024), 2) if size else 0.0,
                "sha256": sha256 or None,
                "download_url": f"https://huggingface.co/{clean_id}/resolve/{rev}/{rfn}",
            }
        )
    # Prioritize GGUF/mmproj weights and larger checkpoints cleanly.
    files.sort(key=lambda f: (0 if str(f["filename"]).lower().endswith(".gguf") else 1, -int(f["size"])))
    cap = max(1, min(80, int(limit or 30)))
    return {
        "ok": True,
        "repo_id": clean_id,
        "revision": rev,
        "pipeline_tag": data.get("pipeline_tag"),
        "downloads": int(data.get("downloads") or 0),
        "likes": int(data.get("likes") or 0),
        "last_modified": _parse_iso_date(str(data.get("lastModified") or "")),
        "total_matching_files": len(files),
        "files": files[:cap],
    }


async def probe_remote_size(url: str, *, headers: dict[str, str] | None = None) -> int | None:
    """Perform a lightweight HTTP HEAD request to determine Content-Length before downloading."""
    parsed = urlparse(url.strip())
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"Unsupported URL scheme {parsed.scheme!r}")
    req_headers = {"User-Agent": _USER_AGENT, **_env_auth_headers_for_url(url, headers)}
    timeout = httpx.Timeout(connect=6.0, read=10.0, write=8.0, pool=8.0)
    try:
        async with httpx.AsyncClient(follow_redirects=True, timeout=timeout, headers=req_headers) as client:
            resp = await client.head(url)
            if resp.status_code < 400 and resp.headers.get("content-length"):
                return int(resp.headers["content-length"])
    except (httpx.HTTPError, ValueError):
        return None
    return None


def verify_file_sha256(path: Path, expected_sha256: str) -> tuple[bool, str]:
    """Stream-verify `path` SHA256 digest in 1 MiB chunks without loading large files into RAM."""
    exp = expected_sha256.strip().lower()
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            h.update(chunk)
    actual = h.hexdigest().lower()
    return actual == exp, actual


async def http_api_request(
    url: str,
    *,
    method: str = "GET",
    headers: dict[str, str] | None = None,
    params: dict[str, Any] | None = None,
    json_body: Any = None,
    use_env_auth: bool = True,
    max_chars: int = 6000,
) -> dict[str, Any]:
    """Direct HTTP JSON/REST request (GET/POST/PUT/PATCH/DELETE) without browser overhead."""
    clean_u = url.strip()
    parsed = urlparse(clean_u)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError("Only http:// or https:// URLs are supported.")
    meth = (method or "GET").strip().upper()
    if meth not in ("GET", "HEAD", "POST", "PUT", "PATCH", "DELETE"):
        raise ValueError(f"Unsupported HTTP method {meth!r}")

    req_headers = {"User-Agent": _USER_AGENT, "Accept": "application/json, text/plain;q=0.9, */*;q=0.8"}
    if use_env_auth:
        req_headers.update(_env_auth_headers_for_url(clean_u, headers))
    elif headers:
        req_headers.update({str(k): str(v) for k, v in headers.items()})

    timeout = httpx.Timeout(connect=6.0, read=20.0, write=15.0, pool=8.0)
    async with httpx.AsyncClient(follow_redirects=True, timeout=timeout, headers=req_headers) as client:
        resp = await client.request(meth, clean_u, params=params, json=json_body)

    ct = str(resp.headers.get("content-type") or "").split(";")[0].strip()
    body_text = resp.text if meth != "HEAD" else ""
    parsed_json: Any = None
    if "json" in ct.lower() or body_text.lstrip().startswith(("{", "[")):
        try:
            parsed_json = resp.json()
        except ValueError:
            parsed_json = None

    out: dict[str, Any] = {
        "ok": resp.status_code < 400,
        "status_code": resp.status_code,
        "method": meth,
        "url": str(resp.url),
        "content_type": ct,
    }
    if parsed_json is not None:
        out["json"] = parsed_json
    elif body_text:
        out["text"] = body_text[: max(200, int(max_chars or 6000))]
    return out
