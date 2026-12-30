"""OpenAI-compatible HTTP/SSE + tokenizer gateway for clean-room C11 `baymax_engine`."""

from __future__ import annotations

import argparse
import hashlib
import http.server
import json
import os
import signal
import socketserver
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from .client import recover_tool_calls_from_text, split_safe_stream_chunk
from .hardware import discover_topology, pin_process_to_cpus


def _pin_to_e_cores() -> None:
    topo = discover_topology()
    if topo.e_core_cpus:
        pin_process_to_cpus(topo.e_core_cpus)
    elif (os.cpu_count() or 0) >= 12:
        pin_process_to_cpus((8, 9, 10, 11))


def _pin_engine_to_p_cores() -> None:
    topo = discover_topology()
    if topo.p_core_cpus:
        pin_process_to_cpus(topo.p_core_cpus)
    elif (os.cpu_count() or 0) >= 12:
        pin_process_to_cpus((0, 1, 2, 3, 4, 5, 6, 7))


def _read_rss_gb(pid: int | None) -> float | None:
    if not pid:
        return None
    try:
        with open(f"/proc/{pid}/status", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return round(int(line.split()[1]) / (1024 * 1024), 2)
    except OSError:
        return None
    return None


def _ensure_vocab_bin(tokenizer_path: str) -> str | None:
    """Build or reuse compact binary token-byte table (`[u32 n][u16 len][bytes...]`) for live C11 GBNF DFA."""
    import struct

    tp = Path(tokenizer_path)
    if not tp.is_file():
        return None
    out_path = tp.parent / ".bxe_vocab.bin"
    try:
        if out_path.is_file() and out_path.stat().st_mtime >= tp.stat().st_mtime and out_path.stat().st_size > 1024:
            return str(out_path)
        data = json.loads(tp.read_text(encoding="utf-8"))
        vocab = ((data.get("model") or {}).get("vocab") or {})
        max_id = max((int(v) for v in vocab.values()), default=-1)
        for at in data.get("added_tokens") or []:
            if isinstance(at, dict) and "id" in at:
                max_id = max(max_id, int(at["id"]))
        if max_id < 0 or max_id > 524287:
            return None
        # Decode HuggingFace GPT-2 byte-level BPE mapping (bytes_to_unicode inverse).
        bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
        cs = bs[:]
        n = 0
        for b in range(256):
            if b not in bs:
                bs.append(b)
                cs.append(256 + n)
                n += 1
        u2b = {chr(c): b for b, c in zip(bs, cs)}
        table: list[bytes] = [b""] * (max_id + 1)
        for piece, tid in vocab.items():
            idx = int(tid)
            if 0 <= idx <= max_id:
                try:
                    raw = bytes(u2b[ch] for ch in piece)
                except KeyError:
                    raw = piece.encode("utf-8", errors="ignore")
                table[idx] = raw[:65535]
        for at in data.get("added_tokens") or []:
            if isinstance(at, dict) and "id" in at and "content" in at:
                idx = int(at["id"])
                if 0 <= idx <= max_id:
                    table[idx] = str(at["content"]).encode("utf-8", errors="ignore")[:65535]
        tmp = out_path.with_suffix(".bin.tmp")
        with tmp.open("wb") as f:
            f.write(struct.pack("<I", len(table)))
            for raw in table:
                f.write(struct.pack("<H", len(raw)))
                if raw:
                    f.write(raw)
        tmp.replace(out_path)
        return str(out_path)
    except Exception:
        return None


def _load_compiled_tokenizer(tokenizer_path: str):
    import tokenizers

    raw = tokenizers.Tokenizer.from_file(tokenizer_path)
    if hasattr(raw, "compile") and not hasattr(raw, "encode"):
        return raw.compile()
    return raw


def render_qwen36_prompt(
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None = None,
    enable_thinking: bool = True,
    preserve_thinking: bool = True,
) -> str:
    """Render Qwen3.6 ChatML + XML `<tools>` + `<think>` template."""
    parts: list[str] = []
    sys_msg = ""
    rest = messages
    if messages and messages[0].get("role") == "system":
        raw_sys = messages[0].get("content")
        sys_msg = raw_sys if isinstance(raw_sys, str) else str(raw_sys or "")
        rest = messages[1:]

    if sys_msg or tools:
        parts.append("<|im_start|>system\n")
        if sys_msg:
            parts.append(sys_msg)
        if tools:
            if sys_msg:
                parts.append("\n\n")
            parts.append("# Tools\n\nYou have access to the following functions:\n\n<tools>")
            for t in tools:
                fn = t.get("function", t) if isinstance(t, dict) else {}
                name = str(fn.get("name") or "")
                desc = str(fn.get("description") or "").strip()
                params = fn.get("parameters") or {}
                parts.append(f"\n<function>\n<name>{name}</name>\n<description>{desc}</description>\n<parameters>")
                props = params.get("properties") if isinstance(params, dict) else {}
                if isinstance(props, dict):
                    for pname, pfields in props.items():
                        pf = pfields if isinstance(pfields, dict) else {}
                        parts.append(f"\n<parameter>\n<name>{pname}</name>")
                        if "type" in pf:
                            parts.append(f"\n<type>{pf['type']}</type>")
                        if "description" in pf:
                            parts.append(f"\n<description>{str(pf['description']).strip()}</description>")
                        parts.append("\n</parameter>")
                req = params.get("required") if isinstance(params, dict) else None
                if req:
                    parts.append(f"\n<required>{json.dumps(req)}</required>")
                parts.append("\n</parameters>\n</function>")
            parts.append(
                "\n</tools>\n\nIf you choose to call a function ONLY reply in the following format:\n\n"
                "<tool_call>\n<function=example_function_name>\n<parameter=param_1>\nvalue_1\n</parameter>\n"
                "</function>\n</tool_call>"
            )
        parts.append("<|im_end|>\n")

    for msg in rest:
        role = str(msg.get("role") or "user")
        raw_c = msg.get("content")
        text = raw_c if isinstance(raw_c, str) else ("" if raw_c is None else str(raw_c))
        if role == "assistant":
            rc = msg.get("reasoning_content")
            if preserve_thinking and isinstance(rc, str) and rc.strip():
                body = f"<think>\n{rc}</think>{text}"
            elif "<think>" in text or "</think>" in text:
                body = text
            else:
                body = f"<think></think>{text}"
            parts.append(f"<|im_start|>assistant\n{body}")
            for tc in msg.get("tool_calls") or []:
                fn = tc.get("function", tc) if isinstance(tc, dict) else {}
                tname = str(fn.get("name") or "")
                targs = fn.get("arguments") or {}
                if isinstance(targs, str):
                    try:
                        targs = json.loads(targs)
                    except ValueError:
                        targs = {}
                parts.append(f"\n<tool_call>\n<function={tname}>\n")
                if isinstance(targs, dict):
                    for k, v in targs.items():
                        sv = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
                        parts.append(f"<parameter={k}>\n{sv}\n</parameter>\n")
                parts.append("</function>\n</tool_call>")
            parts.append("<|im_end|>\n")
        elif role == "tool":
            parts.append(f"<|im_start|>user\n<tool_response>\n{text}\n</tool_response>\n<|im_end|>\n")
        else:
            parts.append(f"<|im_start|>{role}\n{text}<|im_end|>\n")

    parts.append("<|im_start|>assistant\n<think>\n" if enable_thinking else "<|im_start|>assistant\n<think></think>")
    return "".join(parts)


class _NativeBackend:
    def __init__(
        self,
        *,
        engine_bin: str,
        model_path: str,
        tokenizer_path: str,
        ctx: int,
        ram_gb: float,
        mtp: bool,
        mtp_drafts: int,
        scalar_ref: bool,
        model_id: str,
    ) -> None:
        self.engine_bin = engine_bin
        self.model_path = model_path
        self.tokenizer_path = tokenizer_path
        self.ctx = ctx
        self.ram_gb = ram_gb
        self.mtp = mtp
        self.mtp_drafts = mtp_drafts
        self.scalar_ref = scalar_ref
        self.gpu_vram_gb = gpu_vram_gb
        self.model_id = model_id
        self.lock = threading.Lock()
        self.ready_event = threading.Event()
        self.load_error: str | None = None
        self.last_turn: dict[str, Any] = {}
        self.proc: subprocess.Popen[str] | None = None
        self._prefix_memo: dict[str, tuple[list[int], str]] = {}
        self.prefix_cache_dir = Path(model_path).parent / "prefix_cache"
        self.prefix_cache_enabled = os.environ.get("BAYMAX_NO_PREFIX_CACHE") != "1"
        self._tok = _load_compiled_tokenizer(tokenizer_path)

    def start_async(self) -> None:
        cmd = [
            self.engine_bin,
            "--model",
            self.model_path,
            "--ram-gb",
            f"{self.ram_gb:.1f}",
            "--ctx",
            str(self.ctx),
            "--serve-stdio",
        ]
        if self.mtp:
            cmd.extend(["--mtp", "--mtp-drafts", str(self.mtp_drafts)])
        if self.scalar_ref:
            cmd.append("--scalar-ref")
        if self.gpu_vram_gb is not None:
            cmd.extend(["--gpu-vram-gb", f"{self.gpu_vram_gb:.2f}"])
        if os.environ.get("BAYMAX_NO_GBNF") != "1":
            vbin = _ensure_vocab_bin(self.tokenizer_path)
            if vbin:
                cmd.extend(["--vocab-bin", vbin])

        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=sys.stderr,
            text=True,
            bufsize=1,
            preexec_fn=_pin_engine_to_p_cores,
        )

        def _wait_ready() -> None:
            assert self.proc is not None and self.proc.stdout is not None
            ready = self.proc.stdout.readline().strip()
            if ready.startswith("READY "):
                print(f"[baymax-engine-gw] {ready}", file=sys.stderr, flush=True)
                self.ready_event.set()
            else:
                self.load_error = f"baymax_engine failed to start: {ready!r}"
                print(f"[baymax-engine-gw] {self.load_error}", file=sys.stderr, flush=True)

        threading.Thread(target=_wait_ready, daemon=True).start()

    def encode(self, text: str) -> list[int]:
        try:
            enc = self._tok.encode(text, add_special_tokens=False)
        except TypeError:
            enc = self._tok.encode(text)
        return list(enc.ids) if hasattr(enc, "ids") else list(enc)

    def decode(self, ids: list[int]) -> str:
        try:
            return str(self._tok.decode(ids, skip_special_tokens=False))
        except TypeError:
            return str(self._tok.decode(ids))

    def resolve_static_prefix(self, prompt_txt: str, prompt_ids: list[int]) -> tuple[int, str] | None:
        if not self.prefix_cache_enabled or not prompt_txt.startswith("<|im_start|>system\n"):
            return None
        marker = "<|im_end|>\n"
        end_idx = prompt_txt.find(marker)
        if end_idx < 0:
            return None
        static_str = prompt_txt[: end_idx + len(marker)]
        if len(static_str) < 512:
            return None
        key = f"{self.model_path}|{static_str}"
        cached = self._prefix_memo.get(key)
        if cached is None:
            pids = self.encode(static_str)
            if len(pids) < 128:
                return None
            digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]
            snap_path = str(self.prefix_cache_dir / f"bxe_prefix_{digest}.bxesnap")
            cached = (pids, snap_path)
            if len(self._prefix_memo) >= 8:
                self._prefix_memo.clear()
            self._prefix_memo[key] = cached
        pids, snap_path = cached
        if len(prompt_ids) <= len(pids) or prompt_ids[: len(pids)] != pids:
            return None
        try:
            self.prefix_cache_dir.mkdir(parents=True, exist_ok=True)
        except OSError:
            return None
        return len(pids), snap_path

    def eval_gate(self) -> dict[str, Any]:
        if not self.ready_event.is_set() or self.proc is None:
            return {"head_loaded": False, "engine": "baymax_engine"}
        with self.lock:
            assert self.proc.stdin is not None and self.proc.stdout is not None
            try:
                self.proc.stdin.write("GATE\n")
                self.proc.stdin.flush()
                line = self.proc.stdout.readline().strip()
                if line.startswith("GATE "):
                    return json.loads(line[5:])
            except (OSError, ValueError):
                pass
        return {"head_loaded": False, "engine": "baymax_engine"}

    def close(self) -> None:
        if self.proc is None:
            return
        with self.lock:
            if self.proc.poll() is None:
                try:
                    if self.proc.stdin:
                        self.proc.stdin.write("QUIT\n")
                        self.proc.stdin.flush()
                    self.proc.wait(timeout=3.0)
                except Exception:
                    self.proc.kill()


class _ThreadedHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def _make_handler(backend: _NativeBackend):
    class _Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, code: int, obj: dict[str, Any]) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type, X-Baymax-Tool-Stream")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.end_headers()
            self.wfile.write(raw)

        def _emit_chunk(self, obj: dict[str, Any]) -> bool:
            try:
                self.wfile.write(f"data: {json.dumps(obj)}\n\n".encode("utf-8"))
                self.wfile.flush()
                return True
            except (BrokenPipeError, ConnectionResetError, OSError):
                return False

        def _emit_delta(self, req_id: str, created: int, delta: dict[str, Any]) -> bool:
            return self._emit_chunk(
                {
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": backend.model_id,
                    "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                }
            )

        def _generate(
            self,
            prompt_ids: list[int],
            *,
            max_tokens: int,
            temp: float,
            enable_thinking: bool,
            stream: bool,
            req_id: str,
            created: int,
            prefix_spec: tuple[int, str] | None,
        ) -> tuple[str, str, list[dict[str, Any]], dict[str, Any], bool, str | None]:
            pending_ids: list[int] = []
            in_think = enable_thinking
            pending_think = ""
            pending_content = ""
            hold_tool = False
            reasoning_parts: list[str] = []
            content_parts: list[str] = []
            emitted_parts: list[str] = []
            stats: dict[str, Any] = {}
            client_gone = False
            engine_err: str | None = None

            def _cancel() -> None:
                if backend.proc and backend.proc.stdin and backend.proc.poll() is None:
                    try:
                        backend.proc.stdin.write("!\n")
                        backend.proc.stdin.flush()
                    except OSError:
                        pass

            def _emit(delta: dict[str, Any]) -> None:
                nonlocal client_gone
                if not stream or client_gone:
                    return
                if not self._emit_delta(req_id, created, delta):
                    client_gone = True
                    _cancel()

            def _push_content(txt: str) -> None:
                nonlocal pending_content, hold_tool
                if not txt:
                    return
                content_parts.append(txt)
                if hold_tool:
                    return
                pending_content += txt
                low = pending_content.lower()
                if "<tool_call" in low:
                    idx = low.find("<tool_call")
                    prefix = pending_content[:idx]
                    if prefix:
                        emitted_parts.append(prefix)
                        _emit({"content": prefix})
                    pending_content = pending_content[idx:]
                    hold_tool = True
                    return
                safe, held = split_safe_stream_chunk(pending_content)
                pending_content = held
                if safe:
                    emitted_parts.append(safe)
                    _emit({"content": safe})

            def _push_text(txt: str) -> None:
                nonlocal in_think, pending_think
                if not txt:
                    return
                if in_think:
                    pending_think += txt
                    if "</think>" in pending_think:
                        before, after = pending_think.split("</think>", 1)
                        in_think = False
                        pending_think = ""
                        if before:
                            reasoning_parts.append(before)
                            _emit({"reasoning_content": before})
                        if after:
                            _push_content(after)
                    else:
                        last_lt = pending_think.rfind("<")
                        if last_lt != -1 and "</think>".startswith(pending_think[last_lt:]):
                            emit_r = pending_think[:last_lt]
                            pending_think = pending_think[last_lt:]
                        else:
                            emit_r = pending_think
                            pending_think = ""
                        if emit_r:
                            reasoning_parts.append(emit_r)
                            _emit({"reasoning_content": emit_r})
                else:
                    _push_content(txt)

            with backend.lock:
                assert backend.proc is not None and backend.proc.stdin is not None and backend.proc.stdout is not None
                if prefix_spec is not None:
                    plen, ppath = prefix_spec
                    backend.proc.stdin.write(f"PREFIX {plen} {ppath}\n")
                    backend.proc.stdin.flush()
                    _ = backend.proc.stdout.readline()
                ids_str = " ".join(str(i) for i in prompt_ids)
                backend.proc.stdin.write(f"GEN {max_tokens} {temp:.4f} {len(prompt_ids)} {ids_str}\n")
                backend.proc.stdin.flush()
                while True:
                    line = backend.proc.stdout.readline()
                    if not line:
                        break
                    line = line.strip()
                    if line.startswith("TOK "):
                        tid = int(line[4:])
                        if tid in (248046, 248044) or client_gone:
                            continue
                        pending_ids.append(tid)
                        decoded = backend.decode(pending_ids)
                        if decoded.endswith("\ufffd") and len(pending_ids) < 6:
                            continue
                        pending_ids.clear()
                        _push_text(decoded)
                    elif line.startswith("DONE "):
                        for kv in line[5:].split():
                            if "=" in kv:
                                k, v = kv.split("=", 1)
                                try:
                                    stats[k] = float(v) if "." in v else int(v)
                                except ValueError:
                                    stats[k] = v
                        break
                    elif line.startswith("ERR "):
                        engine_err = line[4:].strip()
                        break

            if pending_ids and not client_gone:
                _push_text(backend.decode(pending_ids))
            if in_think and pending_think and not client_gone:
                reasoning_parts.append(pending_think)
                _emit({"reasoning_content": pending_think})
            if not hold_tool and pending_content and not client_gone:
                emitted_parts.append(pending_content)
                _emit({"content": pending_content})

            raw_content = "".join(content_parts)
            cleaned, tool_calls = (
                recover_tool_calls_from_text(raw_content) if "<tool_call" in raw_content.lower() else (raw_content, [])
            )
            already = "".join(emitted_parts).strip()
            if hold_tool and not client_gone and cleaned and cleaned != already:
                tail = cleaned[len(already) :] if already and cleaned.startswith(already) else cleaned
                if tail.strip():
                    _emit({"content": tail})
            return "".join(reasoning_parts), cleaned, tool_calls, stats, client_gone, engine_err

        def do_OPTIONS(self) -> None:  # noqa: N802
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type, X-Baymax-Tool-Stream")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.end_headers()

        def do_GET(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            state = "ready" if backend.ready_event.is_set() else ("error" if backend.load_error else "loading")
            if path in ("/", "/v1", "/api/status"):
                self._send_json(200, {"engine": "baymax_engine", "status": state, "model": backend.model_id})
            elif path == "/health":
                pid = backend.proc.pid if backend.proc else None
                self._send_json(
                    500 if backend.load_error else 200,
                    {
                        "status": "error" if backend.load_error else ("ok" if backend.ready_event.is_set() else "loading"),
                        "state": state,
                        "engine": "baymax_engine",
                        "model": backend.model_id,
                        "context_tokens": backend.ctx,
                        "max_tokens": backend.ctx,
                        "system": {"engine_rss_gb": _read_rss_gb(pid)},
                        "last_turn": backend.last_turn or None,
                        "error": backend.load_error,
                    },
                )
            elif path == "/v1/models":
                self._send_json(200, {"object": "list", "data": [{"id": backend.model_id, "object": "model", "owned_by": "baymax_engine"}]})
            elif path == "/profile":
                self._send_json(200, {"turns": [backend.last_turn] if backend.last_turn else []})
            else:
                self._send_json(404, {"error": "not found", "path": path})

        def do_POST(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            length = int(self.headers.get("Content-Length") or 0)
            body_raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                body = json.loads(body_raw.decode("utf-8"))
            except ValueError:
                self._send_json(400, {"error": "invalid json"})
                return

            if path == "/v1/baymax/gate":
                self._send_json(200, backend.eval_gate())
                return
            if path == "/tokenize":
                self._send_json(200, {"tokens": backend.encode(str(body.get("content") or ""))})
                return
            if path == "/detokenize":
                toks = [int(x) for x in (body.get("tokens") or [])]
                self._send_json(200, {"content": backend.decode(toks)})
                return
            if path not in ("/v1/chat/completions", "/v1/completions"):
                self._send_json(404, {"error": "not found", "path": path})
                return
            if not backend.ready_event.wait(timeout=120.0):
                self._send_json(503, {"error": backend.load_error or "baymax_engine still loading"})
                return

            if path == "/v1/completions":
                prompt_txt = str(body.get("prompt") or "")
                enable_thinking = False
            else:
                enable_thinking = bool(body.get("enable_thinking", False))
                preserve_thinking = bool(body.get("preserve_thinking", True))
                prompt_txt = render_qwen36_prompt(
                    body.get("messages") or [],
                    tools=body.get("tools"),
                    enable_thinking=enable_thinking,
                    preserve_thinking=preserve_thinking,
                )

            max_tokens = int(body.get("max_tokens") or 2048)
            temp = float(body.get("temperature") or 0.0)
            stream = bool(body.get("stream", False))
            prompt_ids = backend.encode(prompt_txt) or [248044]
            if len(prompt_ids) >= backend.ctx - 8:
                self._send_json(400, {"error": f"prompt ({len(prompt_ids)} tokens) exceeds context window ({backend.ctx})"})
                return

            req_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
            created = int(time.time())
            if stream:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()

            prefix_spec = backend.resolve_static_prefix(prompt_txt, prompt_ids) if path == "/v1/chat/completions" else None
            reasoning, cleaned, tool_calls, stats, gone, err = self._generate(
                prompt_ids,
                max_tokens=max_tokens,
                temp=temp,
                enable_thinking=enable_thinking,
                stream=stream,
                req_id=req_id,
                created=created,
                prefix_spec=prefix_spec,
            )
            backend.last_turn = {
                "prompt_tokens": stats.get("prompt", len(prompt_ids)),
                "completion_tokens": stats.get("gen", 0),
                "prefix_reused_tokens": stats.get("reused", 0),
                "mtp_drafted": stats.get("mtp_d", 0),
                "mtp_accepted": stats.get("mtp_a", 0),
                "cache_hits": stats.get("hits", 0),
                "cache_misses": stats.get("misses", 0),
                "ttft_s": stats.get("ttft", 0.0),
                "wall_s": stats.get("wall", 0.0),
                "tokens_per_second": stats.get("tps", 0.0),
                "engine": "baymax_engine",
            }
            if gone:
                return
            if err and not cleaned and not tool_calls:
                if stream:
                    self._emit_delta(req_id, created, {"content": f"[baymax_engine error: {err}]"})
                else:
                    self._send_json(500, {"error": err})
                    return

            finish_reason = "tool_calls" if tool_calls else "stop"
            if stream:
                if tool_calls:
                    delta_tcs = [
                        {
                            "index": i,
                            "id": tc.get("id") or f"call_{i}",
                            "type": "function",
                            "function": tc.get("function") or {},
                        }
                        for i, tc in enumerate(tool_calls)
                    ]
                    if not self._emit_delta(req_id, created, {"tool_calls": delta_tcs}):
                        return
                end_chunk = {
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": backend.model_id,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                    "usage": {
                        "prompt_tokens": backend.last_turn["prompt_tokens"],
                        "completion_tokens": backend.last_turn["completion_tokens"],
                        "total_tokens": backend.last_turn["prompt_tokens"] + backend.last_turn["completion_tokens"],
                    },
                    "timings": dict(backend.last_turn),
                }
                try:
                    self.wfile.write(f"data: {json.dumps(end_chunk)}\n\ndata: [DONE]\n\n".encode("utf-8"))
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    return
            elif path == "/v1/completions":
                self._send_json(
                    200,
                    {"id": req_id, "object": "text_completion", "created": created, "model": backend.model_id,
                     "choices": [{"index": 0, "text": cleaned, "finish_reason": "stop"}]},
                )
            else:
                msg_obj: dict[str, Any] = {"role": "assistant", "content": cleaned}
                if reasoning:
                    msg_obj["reasoning_content"] = reasoning
                if tool_calls:
                    msg_obj["tool_calls"] = tool_calls
                self._send_json(
                    200,
                    {
                        "id": req_id,
                        "object": "chat.completion",
                        "created": created,
                        "model": backend.model_id,
                        "choices": [{"index": 0, "message": msg_obj, "finish_reason": finish_reason}],
                        "usage": {
                            "prompt_tokens": backend.last_turn["prompt_tokens"],
                            "completion_tokens": backend.last_turn["completion_tokens"],
                            "total_tokens": backend.last_turn["prompt_tokens"] + backend.last_turn["completion_tokens"],
                        },
                    },
                )

    return _Handler


def main() -> int:
    parser = argparse.ArgumentParser(description="Clean-room baymax_engine OpenAI/SSE gateway")
    parser.add_argument("--engine-bin", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--ctx", type=int, default=65536)
    parser.add_argument("--ram-gb", type=float, default=12.5)
    parser.add_argument("--mtp", action="store_true")
    parser.add_argument("--mtp-drafts", type=int, default=3)
    parser.add_argument("--scalar-ref", action="store_true")
    parser.add_argument("--gpu-vram-gb", type=float, default=None)
    parser.add_argument("--model-id", default="baymax_v1_35b")
    args = parser.parse_args()

    _pin_to_e_cores()
    backend = _NativeBackend(
        engine_bin=args.engine_bin,
        model_path=args.model,
        tokenizer_path=args.tokenizer,
        ctx=args.ctx,
        ram_gb=args.ram_gb,
        mtp=bool(args.mtp),
        mtp_drafts=int(args.mtp_drafts),
        scalar_ref=bool(args.scalar_ref),
        gpu_vram_gb=args.gpu_vram_gb,
        model_id=args.model_id,
    )
    server = _ThreadedHTTPServer((args.host, args.port), _make_handler(backend))

    def _stop(*_: Any) -> None:
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    backend.start_async()
    print(f"[baymax-engine-gw] listening on http://{args.host}:{args.port}", file=sys.stderr, flush=True)
    try:
        server.serve_forever()
    finally:
        server.server_close()
        backend.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
