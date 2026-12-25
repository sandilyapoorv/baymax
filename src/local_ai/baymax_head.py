"""Laya-style split-conformal decision head trainer and BMHD binary serializer for Baymax."""

from __future__ import annotations

import json
import math
import operator
import shutil
import struct
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

BMHD_MAGIC = b"BMHD"
BMHD_VERSION = 1
BMHD_MAX_HEADS = 8
BMHD_MAX_CLASSES = 16
BMHD_NAME_CAP = 32

DEFAULT_HEAD_SPECS: dict[str, tuple[str, ...]] = {
    "route_lane": ("chat_direct", "web_live", "workspace", "plan_workflow"),
    "web_cat": ("models", "code", "news", "docs", "general"),
    "think_effort": ("off", "low", "medium"),
    "needs_plan": ("direct", "draft_plan"),
}

_WORKSPACE_TOOL_NAMES = frozenset(
    {
        "read_file",
        "list_dir",
        "search_files",
        "find_files",
        "repo_map",
        "write_file",
        "edit_file",
        "multi_edit",
        "delete_file",
        "run_shell",
        "run_command",
        "run_checks",
        "git_info",
        "git_status",
        "git_diff",
        "git_log",
        "system_info",
        "system_logs",
        "job_status",
        "workload_run",
        "memory_search",
        "memory_save",
        "memory_forget",
        "recall_memory",
        "remember_fact",
        "save_lesson",
        "kb_search",
        "kb_index",
    }
)
_WEB_TOOL_NAMES = frozenset({"web_search", "fetch_url", "web_research", "hf_hub", "http_download", "http_api"})
_EDIT_TOOL_NAMES = frozenset({"write_file", "edit_file", "multi_edit"})


@dataclass(frozen=True)
class GateSample:
    """One labeled hidden-state training/calibration example from baymax_engine."""

    prompt: str
    hidden: list[float]
    labels: dict[str, str]


@dataclass(frozen=True)
class FittedHead:
    """Single calibrated linear decision head in `BMHD` format."""

    name: str
    labels: tuple[str, ...]
    temperature: float
    q_hat: float
    bias: tuple[float, ...]
    weights: tuple[tuple[float, ...], ...]  # [n_classes][hidden_dim]


def l2_normalize(vec: Sequence[float]) -> list[float]:
    ss = math.fsum(v * v for v in vec)
    inv = 1.0 / math.sqrt(ss + 1e-8)
    return [v * inv for v in vec]


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return math.fsum(map(operator.mul, a, b))


def _softmax_scaled(logits: Sequence[float], temp: float) -> list[float]:
    t = min(5.0, max(0.5, temp))
    scaled = [z / t for z in logits]
    m = max(scaled)
    exps = [math.exp(v - m) for v in scaled]
    s = math.fsum(exps) or 1.0
    return [e / s for e in exps]


def _fit_linear_classifier(
    xs: list[list[float]],
    ys: list[int],
    n_classes: int,
    *,
    lr: float = 3.2,
    l2: float = 0.006,
    epochs: int = 180,
) -> tuple[list[list[float]], list[float]]:
    """Train L2-regularized multinomial logistic regression over unit-norm hidden vectors."""
    d = len(xs[0])
    w = [[0.0] * d for _ in range(n_classes)]
    vel = [[0.0] * d for _ in range(n_classes)]
    b = [0.0] * n_classes
    n = max(1, len(xs))
    inv_n = 1.0 / float(n)
    mul = operator.mul
    mom = 0.72

    for ep in range(epochs):
        step_lr = lr / (1.0 + 0.015 * ep)
        grad_w = [[0.0] * d for _ in range(n_classes)]
        grad_b = [0.0] * n_classes
        active_updates = 0
        for x, y in zip(xs, ys):
            logits = [sum(map(mul, w[k], x)) + b[k] for k in range(n_classes)]
            probs = _softmax_scaled(logits, 1.0)
            for k in range(n_classes):
                err = probs[k] - (1.0 if k == y else 0.0)
                grad_b[k] += err
                if abs(err) > 1e-4:
                    active_updates += 1
                    gw = grad_w[k]
                    for j in range(d):
                        gw[j] += err * x[j]
        for k in range(n_classes):
            b[k] -= step_lr * (grad_b[k] * inv_n)
            wk = w[k]
            vk = vel[k]
            gwk = grad_w[k]
            for j in range(d):
                g = gwk[j] * inv_n + l2 * wk[j]
                v_new = mom * vk[j] + step_lr * g
                vk[j] = v_new
                wk[j] -= v_new
        if active_updates == 0 and ep >= 40:
            break
    return w, b


def _fit_temperature_and_conformal(
    oof_logits: list[list[float]],
    ys: list[int],
    *,
    alpha: float = 0.12,
) -> tuple[float, float]:
    """Fit clamped temperature T in [0.5, 5.0] and split-conformal quantile q_hat on OOF predictions."""
    best_t = 1.0
    best_nll = float("inf")
    for step in range(46):
        cand_t = 0.5 + 0.1 * step
        nll = 0.0
        for logits, y in zip(oof_logits, ys):
            p = max(1e-7, _softmax_scaled(logits, cand_t)[y])
            nll -= math.log(p)
        if nll < best_nll:
            best_nll = nll
            best_t = cand_t

    scores = sorted(1.0 - _softmax_scaled(logits, best_t)[y] for logits, y in zip(oof_logits, ys))
    n = len(scores)
    if n == 0:
        return best_t, 0.65
    idx = min(n - 1, max(0, int(math.ceil((1.0 - alpha) * (n + 1))) - 1))
    q_hat = min(0.95, max(0.35, float(scores[idx])))
    return best_t, q_hat


def fit_conformal_heads(
    samples: Sequence[GateSample],
    head_specs: dict[str, tuple[str, ...]],
    *,
    n_folds: int = 4,
    alpha: float = 0.12,
) -> tuple[list[FittedHead], dict[str, dict[str, float]]]:
    """Fit calibrated linear + conformal heads with honest out-of-fold temperature & q_hat."""
    if not samples:
        raise ValueError("Need at least one GateSample to fit Baymax head.")
    norm_xs = [l2_normalize(s.hidden) for s in samples]
    fitted: list[FittedHead] = []
    metrics: dict[str, dict[str, float]] = {}

    for head_name, labels in head_specs.items():
        k_cnt = len(labels)
        label_to_idx = {lbl: idx for idx, lbl in enumerate(labels)}
        sub_indices = [i for i, s in enumerate(samples) if s.labels.get(head_name) in label_to_idx]
        if len(sub_indices) < k_cnt * 2:
            raise ValueError(f"Head {head_name!r} has too few samples ({len(sub_indices)}).")
        xs = [norm_xs[i] for i in sub_indices]
        ys = [label_to_idx[samples[i].labels[head_name]] for i in sub_indices]
        dim = len(xs[0])

        def _mean_center(rows: list[list[float]]) -> tuple[list[list[float]], list[float]]:
            inv_r = 1.0 / float(max(1, len(rows)))
            mu = [math.fsum(r[j] for r in rows) * inv_r for j in range(dim)]
            centered = [[r[j] - mu[j] for j in range(dim)] for r in rows]
            return centered, mu

        # Out-of-fold logits ensure temperature T and conformal quantile q_hat aren't overfit.
        oof_logits: list[list[float]] = [[] for _ in xs]
        folds = max(2, min(n_folds, len(xs) // max(1, k_cnt)))
        for f in range(folds):
            val_idx = [idx for idx in range(len(xs)) if idx % folds == f]
            tr_idx = [idx for idx in range(len(xs)) if idx % folds != f]
            tr_c, tr_mu = _mean_center([xs[i] for i in tr_idx])
            tr_y = [ys[i] for i in tr_idx]
            fw, fb = _fit_linear_classifier(tr_c, tr_y, k_cnt)
            for idx in val_idx:
                xc = [xs[idx][j] - tr_mu[j] for j in range(dim)]
                oof_logits[idx] = [_dot(fw[c], xc) + fb[c] for c in range(k_cnt)]

        temp, q_hat = _fit_temperature_and_conformal(oof_logits, ys, alpha=alpha)
        oof_acc = sum(1 for logits, y in zip(oof_logits, ys) if max(range(k_cnt), key=lambda c: logits[c]) == y) / len(ys)
        full_c, full_mu = _mean_center(xs)
        w_full, b_full = _fit_linear_classifier(full_c, ys, k_cnt)
        # Fold -W @ mu into bias so C runtime keeps identical `dot(W, norm(x)) + bias` signature.
        b_folded = tuple(b_full[c] - _dot(w_full[c], full_mu) for c in range(k_cnt))
        fitted.append(
            FittedHead(
                name=head_name,
                labels=tuple(labels),
                temperature=round(temp, 4),
                q_hat=round(q_hat, 4),
                bias=b_folded,
                weights=tuple(tuple(row) for row in w_full),
            )
        )
        metrics[head_name] = {
            "samples": float(len(ys)),
            "oof_acc": round(oof_acc, 4),
            "temperature": round(temp, 4),
            "q_hat": round(q_hat, 4),
        }
    return fitted, metrics


def _pad_bytes(text: str, cap: int) -> bytes:
    raw = text.encode("utf-8")[: cap - 1]
    return raw + b"\x00" * (cap - len(raw))


def write_bmhd(path: Path, heads: Sequence[FittedHead], hidden_dim: int, *, flags: int = 1) -> None:
    """Serialize fitted heads into compact `BMHD` binary readable directly by `baymax_head.h`."""
    if not 1 <= len(heads) <= BMHD_MAX_HEADS:
        raise ValueError(f"Expected 1..{BMHD_MAX_HEADS} heads, got {len(heads)}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:
        fh.write(BMHD_MAGIC)
        fh.write(struct.pack("<4I", BMHD_VERSION, hidden_dim, flags, len(heads)))
        for h in heads:
            k_cnt = len(h.labels)
            if not 2 <= k_cnt <= BMHD_MAX_CLASSES:
                raise ValueError(f"Head {h.name!r} classes {k_cnt} out of 2..{BMHD_MAX_CLASSES}")
            fh.write(_pad_bytes(h.name, BMHD_NAME_CAP))
            fh.write(struct.pack("<Iff", k_cnt, float(h.temperature), float(h.q_hat)))
            for k in range(BMHD_MAX_CLASSES):
                lbl = h.labels[k] if k < k_cnt else ""
                fh.write(_pad_bytes(lbl, BMHD_NAME_CAP))
            biases = [float(h.bias[k]) if k < k_cnt else 0.0 for k in range(BMHD_MAX_CLASSES)]
            fh.write(struct.pack(f"<{BMHD_MAX_CLASSES}f", *biases))
            for k in range(k_cnt):
                row = h.weights[k]
                if len(row) != hidden_dim:
                    raise ValueError(f"Head {h.name!r}[{k}] dim {len(row)} != {hidden_dim}")
                fh.write(struct.pack(f"<{hidden_dim}f", *(float(v) for v in row)))


def _infer_web_category(prompt: str) -> str:
    low = prompt.lower()
    if any(k in low for k in ("qwen", "gemma", "llama", "deepseek", "mistral", "huggingface", "gguf", "moe", "quant", "tok/s", "llm", "model")):
        return "models"
    if any(k in low for k in ("github", "python", "rust", "cmake", "pytest", "traceback", "compile", "error", "api", "sdk", "repo", "function")):
        return "code"
    if any(k in low for k in ("latest", "today", "news", "release", "2026", "announced", "price", "weather", "current")):
        return "news"
    if any(k in low for k in ("docs", "documentation", "spec", "rfc", "guide", "manual", "reference")):
        return "docs"
    return "general"


def infer_turn_labels(
    prompt: str,
    *,
    tools: Sequence[str],
    web_used: int,
    plan_active: bool,
    eff_think: str,
    edited_files_count: int = 0,
) -> dict[str, str]:
    """Derive post-hoc ground-truth Option B labels from actual turn execution telemetry."""
    tool_set = {str(t) for t in tools if t}
    has_workspace = bool(tool_set & _WORKSPACE_TOOL_NAMES)
    has_web = web_used > 0 or bool(tool_set & _WEB_TOOL_NAMES)
    edit_heavy = edited_files_count >= 2 or len(tool_set & _EDIT_TOOL_NAMES) >= 2

    if plan_active or (edit_heavy and len(tool_set) >= 3):
        route_lane = "plan_workflow"
    elif has_workspace:
        route_lane = "workspace"
    elif has_web:
        route_lane = "web_live"
    else:
        route_lane = "chat_direct"

    if plan_active or eff_think in ("medium", "high", "xhigh") or len(tool_set) >= 3:
        think_effort = "medium"
    elif eff_think == "low" or has_web or len(tool_set) >= 1:
        think_effort = "low"
    else:
        think_effort = "off"

    needs_plan = "draft_plan" if (plan_active or edit_heavy) else "direct"
    return {
        "route_lane": route_lane,
        "web_cat": _infer_web_category(prompt) if has_web else "",
        "think_effort": think_effort,
        "needs_plan": needs_plan,
    }


DEFAULT_CALIBRATION_ROWS: tuple[tuple[str, dict[str, str]], ...] = (
    # --- chat_direct (greetings, static concepts, deep self-contained reasoning) ---
    ("hey", {"route_lane": "chat_direct", "web_cat": "", "think_effort": "off", "needs_plan": "direct"}),
    ("hello baymax, good morning!", {"route_lane": "chat_direct", "web_cat": "", "think_effort": "off", "needs_plan": "direct"}),
    ("thanks mate, that worked great", {"route_lane": "chat_direct", "web_cat": "", "think_effort": "off", "needs_plan": "direct"}),
    ("write a small python one-liner to reverse a dictionary", {"route_lane": "chat_direct", "web_cat": "", "think_effort": "off", "needs_plan": "direct"}),
    ("translate 'how are you today' to japanese", {"route_lane": "chat_direct", "web_cat": "", "think_effort": "off", "needs_plan": "direct"}),
    ("who invented the Linux kernel?", {"route_lane": "chat_direct", "web_cat": "", "think_effort": "off", "needs_plan": "direct"}),
    ("explain what speculative decoding is in simple words", {"route_lane": "chat_direct", "web_cat": "", "think_effort": "low", "needs_plan": "direct"}),
    ("what is the difference between L1 cache and RAM latency?", {"route_lane": "chat_direct", "web_cat": "", "think_effort": "low", "needs_plan": "direct"}),
    ("how does softmax temperature scaling change probabilities?", {"route_lane": "chat_direct", "web_cat": "", "think_effort": "low", "needs_plan": "direct"}),
    ("what is AVX-VNNI and why does int8 matmul use it?", {"route_lane": "chat_direct", "web_cat": "", "think_effort": "low", "needs_plan": "direct"}),
    ("compare TCP vs UDP for real-time telemetry", {"route_lane": "chat_direct", "web_cat": "", "think_effort": "low", "needs_plan": "direct"}),
    ("why do mixture of experts models have smaller active parameters?", {"route_lane": "chat_direct", "web_cat": "", "think_effort": "low", "needs_plan": "direct"}),
    ("give me a 3 bullet summary of Rust ownership rules", {"route_lane": "chat_direct", "web_cat": "", "think_effort": "low", "needs_plan": "direct"}),
    ("what does KV cache prefix reuse mean?", {"route_lane": "chat_direct", "web_cat": "", "think_effort": "low", "needs_plan": "direct"}),
    ("derive the memory bandwidth bottleneck math for token decoding at Q4_K_M on DDR5", {"route_lane": "chat_direct", "web_cat": "", "think_effort": "medium", "needs_plan": "direct"}),
    ("analyze tradeoffs between GQA, MLA latent attention, and DeltaNet recurrence for long-context RAM", {"route_lane": "chat_direct", "web_cat": "", "think_effort": "medium", "needs_plan": "direct"}),

    # --- web_live: models (13 balanced rows) ---
    ("hey , what are the latest qwen models ?", {"route_lane": "web_live", "web_cat": "models", "think_effort": "low", "needs_plan": "direct"}),
    ("what are the newest gemma models released by Google?", {"route_lane": "web_live", "web_cat": "models", "think_effort": "low", "needs_plan": "direct"}),
    ("check huggingface for the newest deepseek GGUF release", {"route_lane": "web_live", "web_cat": "models", "think_effort": "low", "needs_plan": "direct"}),
    ("did Alibaba launch Qwen4 with SSD offload this month?", {"route_lane": "web_live", "web_cat": "models", "think_effort": "low", "needs_plan": "direct"}),
    ("which open-weight coding model tops benchmarks right now?", {"route_lane": "web_live", "web_cat": "models", "think_effort": "low", "needs_plan": "direct"}),
    ("what are the newest HuggingFace trending models today?", {"route_lane": "web_live", "web_cat": "models", "think_effort": "low", "needs_plan": "direct"}),
    ("how many parameters does Qwen4-35B-A3B have on huggingface?", {"route_lane": "web_live", "web_cat": "models", "think_effort": "low", "needs_plan": "direct"}),
    ("find Q4_K_M GGUF weights for Llama 4 Scout on Hugging Face", {"route_lane": "web_live", "web_cat": "models", "think_effort": "low", "needs_plan": "direct"}),
    ("is there an abliterated or heretic fine-tune of Gemma 4 12B on HF?", {"route_lane": "web_live", "web_cat": "models", "think_effort": "low", "needs_plan": "direct"}),
    ("compare Mistal Small 4 vs Qwen3.5 9B SWE-bench scores on HuggingFace", {"route_lane": "web_live", "web_cat": "models", "think_effort": "medium", "needs_plan": "direct"}),
    ("check if DeepSeek V4 lite weights are available in safetensors", {"route_lane": "web_live", "web_cat": "models", "think_effort": "low", "needs_plan": "direct"}),
    ("what is the active parameter count and KV head count of Qwen3.6-35B?", {"route_lane": "web_live", "web_cat": "models", "think_effort": "low", "needs_plan": "direct"}),
    ("which 1B parameter small language model scores highest on MMLU-Pro right now?", {"route_lane": "web_live", "web_cat": "models", "think_effort": "medium", "needs_plan": "direct"}),

    # --- web_live: code (13 balanced rows) ---
    ("search github for laya modernbert decision engine releases", {"route_lane": "web_live", "web_cat": "code", "think_effort": "low", "needs_plan": "direct"}),
    ("check stackoverflow best way to cancel an asyncio task cleanly", {"route_lane": "web_live", "web_cat": "code", "think_effort": "low", "needs_plan": "direct"}),
    ("find github issues for llama.cpp Q6_K AVX-VNNI bug", {"route_lane": "web_live", "web_cat": "code", "think_effort": "low", "needs_plan": "direct"}),
    ("look up ggml-org/llama.cpp recent PRs for DeltaNet quantized KV", {"route_lane": "web_live", "web_cat": "code", "think_effort": "low", "needs_plan": "direct"}),
    ("find the official GitHub repo for Cisco Antares vulnerability localization", {"route_lane": "web_live", "web_cat": "code", "think_effort": "low", "needs_plan": "direct"}),
    ("check PyPI latest release version of textual and prompt_toolkit", {"route_lane": "web_live", "web_cat": "code", "think_effort": "off", "needs_plan": "direct"}),
    ("how do developers fix CUDA illegal memory access in vllm flash-attn 3?", {"route_lane": "web_live", "web_cat": "code", "think_effort": "low", "needs_plan": "direct"}),
    ("search GitHub for rust candle Q4_K_M quantization kernel example", {"route_lane": "web_live", "web_cat": "code", "think_effort": "low", "needs_plan": "direct"}),
    ("check GitHub releases for whisper.cpp tiny.en ggml binary", {"route_lane": "web_live", "web_cat": "code", "think_effort": "off", "needs_plan": "direct"}),
    ("find why gcc 15 breaks -flto builds with undefined reference in C23", {"route_lane": "web_live", "web_cat": "code", "think_effort": "medium", "needs_plan": "direct"}),
    ("look up python sqlite3 FTS5 bm25 ranking SQL snippet online", {"route_lane": "web_live", "web_cat": "code", "think_effort": "low", "needs_plan": "direct"}),
    ("check npm package latest version of @anthropic-ai/claude-code", {"route_lane": "web_live", "web_cat": "code", "think_effort": "off", "needs_plan": "direct"}),
    ("find open source FastAPI streaming SSE error handling pattern on GitHub", {"route_lane": "web_live", "web_cat": "code", "think_effort": "low", "needs_plan": "direct"}),

    # --- web_live: news (13 balanced rows) ---
    ("who is the current CEO of OpenAI today?", {"route_lane": "web_live", "web_cat": "news", "think_effort": "off", "needs_plan": "direct"}),
    ("what happened in tech news this week?", {"route_lane": "web_live", "web_cat": "news", "think_effort": "low", "needs_plan": "direct"}),
    ("check latest Fedora 43 kernel regressions on google/news", {"route_lane": "web_live", "web_cat": "news", "think_effort": "low", "needs_plan": "direct"}),
    ("did NVIDIA announce new Rubin or Blackwell Ultra laptop GPUs recently?", {"route_lane": "web_live", "web_cat": "news", "think_effort": "low", "needs_plan": "direct"}),
    ("what major cybersecurity vulnerabilities were disclosed this month?", {"route_lane": "web_live", "web_cat": "news", "think_effort": "low", "needs_plan": "direct"}),
    ("any recent updates from DeepMind on Gemini 3 or Gemma open weights news?", {"route_lane": "web_live", "web_cat": "news", "think_effort": "low", "needs_plan": "direct"}),
    ("summarize the latest AI regulation news in the EU today", {"route_lane": "web_live", "web_cat": "news", "think_effort": "low", "needs_plan": "direct"}),
    ("who won the Formula 1 race last weekend?", {"route_lane": "web_live", "web_cat": "news", "think_effort": "off", "needs_plan": "direct"}),
    ("check latest Linux 6.18 or 6.19 scheduler news announcements", {"route_lane": "web_live", "web_cat": "news", "think_effort": "low", "needs_plan": "direct"}),
    ("did KDE Plasma 6.6 release yet this year?", {"route_lane": "web_live", "web_cat": "news", "think_effort": "off", "needs_plan": "direct"}),
    ("what new developer announcements came out of Google I/O or NeurIPS recently?", {"route_lane": "web_live", "web_cat": "news", "think_effort": "low", "needs_plan": "direct"}),
    ("check recent DDR5 memory pricing trend news in 2026", {"route_lane": "web_live", "web_cat": "news", "think_effort": "low", "needs_plan": "direct"}),
    ("any breaking outage news for Cloudflare or GitHub today?", {"route_lane": "web_live", "web_cat": "news", "think_effort": "off", "needs_plan": "direct"}),

    # --- web_live: docs (13 balanced rows) ---
    ("find python httpx AsyncClient timeout docs online", {"route_lane": "web_live", "web_cat": "docs", "think_effort": "low", "needs_plan": "direct"}),
    ("what changed in Python 3.15 asyncio release notes?", {"route_lane": "web_live", "web_cat": "docs", "think_effort": "low", "needs_plan": "direct"}),
    ("read the FastAPI lifespan documentation online", {"route_lane": "web_live", "web_cat": "docs", "think_effort": "low", "needs_plan": "direct"}),
    ("look up pytest monkeypatch official reference docs", {"route_lane": "web_live", "web_cat": "docs", "think_effort": "low", "needs_plan": "direct"}),
    ("check systemd journalctl manual flags for filtering by priority", {"route_lane": "web_live", "web_cat": "docs", "think_effort": "off", "needs_plan": "direct"}),
    ("find KDE kwriteconfig6 CLI specification and config group syntax", {"route_lane": "web_live", "web_cat": "docs", "think_effort": "low", "needs_plan": "direct"}),
    ("read the official OpenAI Responses / ChatCompletions reasoning_effort API spec", {"route_lane": "web_live", "web_cat": "docs", "think_effort": "low", "needs_plan": "direct"}),
    ("look up POSIX madvise MADV_WILLNEED manual page documentation", {"route_lane": "web_live", "web_cat": "docs", "think_effort": "low", "needs_plan": "direct"}),
    ("check Flatpak documentation for headless runtime permissions override", {"route_lane": "web_live", "web_cat": "docs", "think_effort": "low", "needs_plan": "direct"}),
    ("read the official bubblewrap bwrap CLI flags documentation", {"route_lane": "web_live", "web_cat": "docs", "think_effort": "low", "needs_plan": "direct"}),
    ("find PipeWire pw-record official manpage sample rate options", {"route_lane": "web_live", "web_cat": "docs", "think_effort": "off", "needs_plan": "direct"}),
    ("look up GCC march=native / avxvnni compiler flag reference manual", {"route_lane": "web_live", "web_cat": "docs", "think_effort": "low", "needs_plan": "direct"}),
    ("check Hugging Face Hub HTTP API reference for repo file metadata", {"route_lane": "web_live", "web_cat": "docs", "think_effort": "low", "needs_plan": "direct"}),

    # --- web_live: general (13 balanced rows) ---
    ("look up the current INR to USD exchange rate", {"route_lane": "web_live", "web_cat": "general", "think_effort": "off", "needs_plan": "direct"}),
    ("check NVIDIA stock price today", {"route_lane": "web_live", "web_cat": "general", "think_effort": "off", "needs_plan": "direct"}),
    ("who is the current president of France?", {"route_lane": "web_live", "web_cat": "general", "think_effort": "off", "needs_plan": "direct"}),
    ("what is the weather forecast in Delhi today?", {"route_lane": "web_live", "web_cat": "general", "think_effort": "off", "needs_plan": "direct"}),
    ("what time does the Indian stock market NSE open and close in IST?", {"route_lane": "web_live", "web_cat": "general", "think_effort": "off", "needs_plan": "direct"}),
    ("check current gold rate per 10 grams in India today", {"route_lane": "web_live", "web_cat": "general", "think_effort": "off", "needs_plan": "direct"}),
    ("how much does a 64GB DDR5 5600 SO-DIMM laptop kit cost in India right now?", {"route_lane": "web_live", "web_cat": "general", "think_effort": "low", "needs_plan": "direct"}),
    ("what is the current population of Tokyo metro area?", {"route_lane": "web_live", "web_cat": "general", "think_effort": "off", "needs_plan": "direct"}),
    ("when is the next total solar eclipse visible from India?", {"route_lane": "web_live", "web_cat": "general", "think_effort": "off", "needs_plan": "direct"}),
    ("check current Bitcoin price in USD", {"route_lane": "web_live", "web_cat": "general", "think_effort": "off", "needs_plan": "direct"}),
    ("what are the best Crucial or Samsung 64GB DDR5 5600 SODIMM SKUs available to buy?", {"route_lane": "web_live", "web_cat": "general", "think_effort": "low", "needs_plan": "direct"}),
    ("is Telegram official desktop app available on Flathub right now?", {"route_lane": "web_live", "web_cat": "general", "think_effort": "off", "needs_plan": "direct"}),
    ("what is the current train travel time from New Delhi to Mumbai on Vande Bharat?", {"route_lane": "web_live", "web_cat": "general", "think_effort": "off", "needs_plan": "direct"}),

    # --- workspace (local file reads, git_info, system_logs, checks) ---
    ("list files in src/local_ai", {"route_lane": "workspace", "web_cat": "", "think_effort": "off", "needs_plan": "direct"}),
    ("read lines 1 to 50 of src/local_ai/client.py", {"route_lane": "workspace", "web_cat": "", "think_effort": "off", "needs_plan": "direct"}),
    ("search where soft_think_budget_for is defined in the repo", {"route_lane": "workspace", "web_cat": "", "think_effort": "off", "needs_plan": "direct"}),
    ("check git status and recent commits", {"route_lane": "workspace", "web_cat": "", "think_effort": "off", "needs_plan": "direct"}),
    ("show git diff of my uncommitted edits in tools.py", {"route_lane": "workspace", "web_cat": "", "think_effort": "off", "needs_plan": "direct"}),
    ("how much free RAM and disk space do I have right now?", {"route_lane": "workspace", "web_cat": "", "think_effort": "off", "needs_plan": "direct"}),
    ("check CPU temperature and battery status on this laptop", {"route_lane": "workspace", "web_cat": "", "think_effort": "off", "needs_plan": "direct"}),
    ("inspect failed systemd services and recent journal errors", {"route_lane": "workspace", "web_cat": "", "think_effort": "low", "needs_plan": "direct"}),
    ("list all listening TCP/UDP ports on this machine", {"route_lane": "workspace", "web_cat": "", "think_effort": "off", "needs_plan": "direct"}),
    ("run pytest to check if tests currently pass", {"route_lane": "workspace", "web_cat": "", "think_effort": "off", "needs_plan": "direct"}),
    ("inspect pyproject.toml dependencies", {"route_lane": "workspace", "web_cat": "", "think_effort": "off", "needs_plan": "direct"}),
    ("find all TODO comments inside src/", {"route_lane": "workspace", "web_cat": "", "think_effort": "off", "needs_plan": "direct"}),
    ("show my CPU P-core and E-core layout on this laptop", {"route_lane": "workspace", "web_cat": "", "think_effort": "off", "needs_plan": "direct"}),
    ("read colibri/c/baymax_head.h and summarize its binary layout", {"route_lane": "workspace", "web_cat": "", "think_effort": "low", "needs_plan": "direct"}),
    ("check which python packages are installed in .venv", {"route_lane": "workspace", "web_cat": "", "think_effort": "off", "needs_plan": "direct"}),
    ("recall what RAM cap we locked for baymax", {"route_lane": "workspace", "web_cat": "", "think_effort": "off", "needs_plan": "direct"}),

    # --- plan_workflow (multi-step edit/refactor/research+implement workflows) ---
    ("audit src/local_ai/tools.py for race conditions, fix them, and run pytest", {"route_lane": "plan_workflow", "web_cat": "", "think_effort": "medium", "needs_plan": "draft_plan"}),
    ("research latest Qwen4 vs DeepSeek MoE models online and build a comparison markdown report", {"route_lane": "plan_workflow", "web_cat": "models", "think_effort": "medium", "needs_plan": "draft_plan"}),
    ("add a new /export command to app.py, write unit tests for it, and verify pytest passes", {"route_lane": "plan_workflow", "web_cat": "", "think_effort": "medium", "needs_plan": "draft_plan"}),
    ("find why KV prefix misses happen across turns, patch app.py, and benchmark speed before and after", {"route_lane": "plan_workflow", "web_cat": "", "think_effort": "medium", "needs_plan": "draft_plan"}),
    ("compare how laya calibration and clef_head work in our repo and draft a unified integration module", {"route_lane": "plan_workflow", "web_cat": "", "think_effort": "medium", "needs_plan": "draft_plan"}),
    ("refactor internet.py to cache domain lookups cleanly across search and research, then run all tests", {"route_lane": "plan_workflow", "web_cat": "", "think_effort": "medium", "needs_plan": "draft_plan"}),
    ("build a CLI subcommand to re-calibrate baymax_gate.bin from user logs and add test coverage", {"route_lane": "plan_workflow", "web_cat": "", "think_effort": "medium", "needs_plan": "draft_plan"}),
    ("inspect every error handling path in baymax_head.h and openai_server.py and harden edge cases", {"route_lane": "plan_workflow", "web_cat": "", "think_effort": "medium", "needs_plan": "draft_plan"}),
    ("investigate why search_files slowed down on large directories, optimize it, and verify speedup", {"route_lane": "plan_workflow", "web_cat": "", "think_effort": "medium", "needs_plan": "draft_plan"}),
    ("design and implement an offline telemetry viewer command showing per-turn tok/s and RAM", {"route_lane": "plan_workflow", "web_cat": "", "think_effort": "medium", "needs_plan": "draft_plan"}),
    ("research the top 3 abliterated Qwen4 GGUFs under 25GB, verify quant specs, and recommend the best fit for 15GB RAM", {"route_lane": "plan_workflow", "web_cat": "models", "think_effort": "medium", "needs_plan": "draft_plan"}),
    ("debug why the C build emitted unused variable warnings, clean them up, rebuild LTO, and check tests", {"route_lane": "plan_workflow", "web_cat": "", "think_effort": "medium", "needs_plan": "draft_plan"}),
)


def load_gate_log_rows(
    gate_logs_path: Path,
    head_specs: dict[str, tuple[str, ...]] = DEFAULT_HEAD_SPECS,
    *,
    max_rows: int = 400,
) -> tuple[list[tuple[str, dict[str, str], str]], int]:
    """Load valid `(prompt, labels, cwd)` records from `gate_logs.jsonl`, deduplicated newest-first."""
    if not gate_logs_path.is_file():
        return [], 0
    dedup: dict[str, tuple[str, dict[str, str], str]] = {}
    mismatches = 0
    for ln in gate_logs_path.read_text(encoding="utf-8", errors="replace").splitlines():
        ln = ln.strip()
        if not ln:
            continue
        try:
            obj = json.loads(ln)
        except ValueError:
            continue
        prompt = str(obj.get("prompt") or "").strip()
        override = obj.get("override_labels")
        labels_raw = override if isinstance(override, dict) else obj.get("inferred_labels")
        if not prompt or not isinstance(labels_raw, dict):
            continue
        clean_labels: dict[str, str] = {}
        valid = True
        for head_name, allowed in head_specs.items():
            val = str(labels_raw.get(head_name) or "")
            if head_name == "web_cat" and val == "":
                clean_labels[head_name] = ""
                continue
            if val not in allowed:
                valid = False
                break
            clean_labels[head_name] = val
        if not valid:
            continue
        if obj.get("mismatch") is True:
            mismatches += 1
        cwd_hint = str(obj.get("cwd") or "")
        dedup[prompt.lower()] = (prompt, clean_labels, cwd_hint)
    rows = list(dedup.values())[-max_rows:]
    return rows, mismatches


def load_cached_hidden_samples(cache_file: Path) -> list[GateSample]:
    """Load cached hidden-state vectors from `.baymax/calib_hidden_cache.json`."""
    if not cache_file.is_file():
        return []
    try:
        raw = json.loads(cache_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    if not isinstance(raw, list):
        return []
    out: list[GateSample] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        prompt = str(item.get("prompt") or "").strip()
        hidden = item.get("hidden")
        labels = item.get("labels")
        if prompt and isinstance(hidden, list) and hidden and isinstance(labels, dict):
            out.append(GateSample(prompt=prompt, hidden=[float(v) for v in hidden], labels={str(k): str(v) for k, v in labels.items()}))
    return out


async def recalibrate_bmhd_from_logs(
    *,
    base_rows: Sequence[tuple[str, dict[str, str]]],
    gate_logs_path: Path | None,
    cache_file: Path,
    out_path: Path,
    head_specs: dict[str, tuple[str, ...]] = DEFAULT_HEAD_SPECS,
    hidden_fetcher: Callable[[str, str], Awaitable[list[float] | None]] | None = None,
    from_cache_only: bool = False,
    dry_run: bool = False,
    n_folds: int = 4,
    alpha: float = 0.12,
) -> dict[str, Any]:
    """Merge baseline calibration rows with live `gate_logs.jsonl` telemetry, collect missing hidden vectors, refit `BMHD`, and write atomically."""
    cached_list = load_cached_hidden_samples(cache_file)
    cached_by_prompt: dict[str, list[float]] = {s.prompt.strip().lower(): s.hidden for s in cached_list}

    # Combine base rows with telemetry rows (telemetry updates labels for matching prompts and adds new prompts).
    merged_rows: dict[str, tuple[str, dict[str, str], str]] = {
        p.strip().lower(): (p.strip(), dict(lbls), "") for p, lbls in base_rows
    }
    log_rows: list[tuple[str, dict[str, str], str]] = []
    mismatches = 0
    if gate_logs_path is not None:
        log_rows, mismatches = load_gate_log_rows(gate_logs_path, head_specs)
        for prompt, lbls, cwd_hint in log_rows:
            merged_rows[prompt.strip().lower()] = (prompt, lbls, cwd_hint)

    samples: list[GateSample] = []
    newly_collected = 0
    for key, (prompt, lbls, cwd_hint) in merged_rows.items():
        hidden = cached_by_prompt.get(key)
        if hidden is None and not from_cache_only and hidden_fetcher is not None:
            fetched = await hidden_fetcher(prompt, cwd_hint)
            if isinstance(fetched, list) and fetched:
                hidden = [float(v) for v in fetched]
                cached_by_prompt[key] = hidden
                newly_collected += 1
        if hidden is not None:
            samples.append(GateSample(prompt=prompt, hidden=hidden, labels=lbls))

    if len(samples) < 8:
        raise RuntimeError(
            f"Only {len(samples)} calibration samples have hidden vectors (need >= 8). "
            "Run live baymax engine or provide a populated calib_hidden_cache.json."
        )

    if newly_collected > 0 and not dry_run:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(
            json.dumps([{"prompt": s.prompt, "labels": s.labels, "hidden": s.hidden} for s in samples]),
            encoding="utf-8",
        )

    hidden_dim = len(samples[0].hidden)
    heads, metrics = fit_conformal_heads(samples, head_specs, n_folds=n_folds, alpha=alpha)

    backup_path: Path | None = None
    if not dry_run:
        if out_path.is_file():
            backup_path = out_path.with_suffix(out_path.suffix + ".bak")
            shutil.copy2(out_path, backup_path)
        tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
        write_bmhd(tmp_path, heads, hidden_dim, flags=1)
        tmp_path.replace(out_path)

    return {
        "ok": True,
        "dry_run": dry_run,
        "out_path": str(out_path),
        "backup_path": str(backup_path) if backup_path else None,
        "base_samples": len(base_rows),
        "telemetry_rows_loaded": len(log_rows),
        "telemetry_mismatches": mismatches,
        "total_samples": len(samples),
        "newly_collected": newly_collected,
        "hidden_dim": hidden_dim,
        "metrics": metrics,
    }
