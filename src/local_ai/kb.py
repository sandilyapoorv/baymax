"""Zero-bloat SQLite FTS5 lexical + AST code index (`~/.baymax/kb.db`).

Source code files use pure SQLite FTS5 (BM25 with identifier splitting) plus AST
symbol tables (`symbols`) with zero vector embedding generation or storage.
Non-code memories (`episodic`, `web`, notes) keep optional 256-d compact vectors.
"""

from __future__ import annotations

import ast
import contextlib
import hashlib
import json
import math
import os
import re
import shutil
import sqlite3
import struct
import subprocess
import time
from pathlib import Path
from typing import Any

_VECTOR_DIM = 256
_INDEX_SKIP_DIRS = frozenset(
    {".git", ".venv", "venv", "node_modules", "__pycache__", ".pytest_cache", ".run", "models", "dist", "build"}
)
_CODE_FILE_EXTS = frozenset(
    {
        ".py",
        ".c",
        ".h",
        ".cpp",
        ".hpp",
        ".cu",
        ".sh",
        ".ts",
        ".tsx",
        ".js",
        ".jsx",
        ".rs",
        ".go",
        ".sql",
        ".kt",
        ".kts",
        ".java",
        ".gradle",
    }
)
_TEXT_EXTS = _CODE_FILE_EXTS | frozenset(
    {
        ".md",
        ".txt",
        ".json",
        ".toml",
        ".yaml",
        ".yml",
        ".ini",
        ".cfg",
    }
)
_MAX_FILE_BYTES = 512 * 1024
_CHUNK_LINES = 50
_CHUNK_OVERLAP = 8
_MAX_CHUNK_CHARS = 1400


def _tokenize_features(text: str) -> list[str]:
    """Extract lowercase words, split snake/camel sub-tokens, and compact char trigrams."""
    if not text:
        return []
    feats: list[str] = []
    # Split camelCase first so `assessTurnConfidence` -> `assess Turn Confidence`.
    expanded = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)
    words = re.findall(r"[A-Za-z0-9_.-]{2,}", expanded.lower())
    for w in words[:400]:
        feats.append(w)
        if "_" in w or "-" in w or "." in w:
            for part in re.split(r"[_.-]+", w):
                if len(part) >= 2:
                    feats.append(part)
        if 4 <= len(w) <= 24:
            for i in range(len(w) - 2):
                feats.append(w[i : i + 3])
    return feats


def _embed_text(text: str) -> bytes:
    """Compute a 256-dim L2-normalized signed projection embedding quantized to int8 (256 B)."""
    vec = [0.0] * _VECTOR_DIM
    feats = _tokenize_features(text)
    if not feats:
        return b"\x00" * _VECTOR_DIM
    for feat in feats:
        digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=4).digest()
        h = int.from_bytes(digest, "little")
        bucket = h & (_VECTOR_DIM - 1)
        sign = 1.0 if ((h >> 8) & 1) else -1.0
        vec[bucket] += sign
    norm = math.sqrt(sum(v * v for v in vec))
    if norm <= 1e-12:
        return b"\x00" * _VECTOR_DIM
    scale = 127.0 / norm
    q = tuple(max(-127, min(127, int(round(v * scale)))) for v in vec)
    return struct.pack("256b", *q)


def _embed_float(text: str) -> list[float]:
    raw = _embed_text(text)
    vals = struct.unpack("256b", raw)
    norm = math.sqrt(sum(v * v for v in vals)) or 1.0
    return [v / norm for v in vals]


def _cosine_int8(q_float: list[float], blob: bytes) -> float:
    if len(blob) != _VECTOR_DIM:
        return 0.0
    vals = struct.unpack("256b", blob)
    dot = 0.0
    v_norm_sq = 0
    for qv, bv in zip(q_float, vals):
        dot += qv * bv
        v_norm_sq += bv * bv
    if v_norm_sq <= 0:
        return 0.0
    return dot / math.sqrt(v_norm_sq)


def _fts5_query_expr(query: str) -> str:
    """Build a safe SQLite FTS5 query string preserving full symbols and split sub-tokens."""
    deduped: list[str] = []

    def _add(tok: str) -> None:
        t = tok.strip().lower()
        if len(t) >= 2 and t not in deduped:
            deduped.append(t)

    for raw in re.findall(r"[A-Za-z0-9_]{2,}", query or ""):
        _add(raw)
        if "_" in raw:
            for part in raw.split("_"):
                _add(part)
        camel = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", raw)
        if camel != raw:
            for part in camel.split():
                _add(part)
    if not deduped:
        return ""
    escaped = [f'"{t}"' for t in deduped[:10]]
    return " OR ".join(escaped)


def _chunk_file_lines(text: str) -> list[tuple[int, int, str]]:
    """Split text into overlapping line-bounded chunks `(start_line, end_line, content)`."""
    lines = text.splitlines()
    if not lines:
        return []
    chunks: list[tuple[int, int, str]] = []
    idx = 0
    n = len(lines)
    while idx < n:
        end = min(n, idx + _CHUNK_LINES)
        block = "\n".join(lines[idx:end])
        while len(block) > _MAX_CHUNK_CHARS and end > idx + 8:
            end -= 4
            block = "\n".join(lines[idx:end])
        if block.strip():
            chunks.append((idx + 1, end, block))
        if end >= n:
            break
        idx = max(idx + 1, end - _CHUNK_OVERLAP)
    return chunks


def _read_indexable_text(path: Path) -> str | None:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        pdftotext = shutil.which("pdftotext")
        if not pdftotext:
            return None
        try:
            proc = subprocess.run(
                [pdftotext, "-q", str(path), "-"],
                capture_output=True,
                text=True,
                timeout=8,
                check=False,
            )
            return proc.stdout if proc.returncode == 0 and proc.stdout.strip() else None
        except (OSError, subprocess.SubprocessError):
            return None
    if suffix not in _TEXT_EXTS and path.name not in {"Makefile", "Dockerfile", "README", "LICENSE"}:
        return None
    try:
        if path.stat().st_size > _MAX_FILE_BYTES:
            return None
        data = path.read_bytes()
        if b"\x00" in data[:2048]:
            return None
        return data.decode("utf-8", errors="replace")
    except OSError:
        return None


def _extract_symbols(fp: Path, text: str) -> list[tuple[str, str, str, int, int, str]]:
    """Extract concise `(name, kind, signature, start_line, end_line, doc)` symbols from code files."""
    ext = fp.suffix.lower()
    out: list[tuple[str, str, str, int, int, str]] = []
    if ext == ".py":
        try:
            tree = ast.parse(text, filename=str(fp))
        except SyntaxError:
            return out

        def _fmt_args(args: ast.arguments) -> str:
            names = [a.arg for a in args.posonlyargs] + [a.arg for a in args.args]
            if args.vararg:
                names.append("*" + args.vararg.arg)
            names.extend(a.arg for a in args.kwonlyargs)
            if args.kwarg:
                names.append("**" + args.kwarg.arg)
            if len(names) > 5:
                return ", ".join(names[:4]) + ", ..."
            return ", ".join(names)

        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                doc = (ast.get_docstring(node) or "").splitlines()[0][:80] if ast.get_docstring(node) else ""
                out.append((node.name, "class", f"class {node.name}", node.lineno, getattr(node, "end_lineno", node.lineno), doc))
                for child in node.body:
                    if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        sig = f"{node.name}.{child.name}({_fmt_args(child.args)})"
                        cdoc = (ast.get_docstring(child) or "").splitlines()[0][:80] if ast.get_docstring(child) else ""
                        out.append(
                            (
                                f"{node.name}.{child.name}",
                                "method",
                                sig,
                                child.lineno,
                                getattr(child, "end_lineno", child.lineno),
                                cdoc,
                            )
                        )
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                sig = f"{node.name}({_fmt_args(node.args)})"
                doc = (ast.get_docstring(node) or "").splitlines()[0][:80] if ast.get_docstring(node) else ""
                out.append((node.name, "def", sig, node.lineno, getattr(node, "end_lineno", node.lineno), doc))
        return out[:80]

    if ext in {".c", ".h", ".cpp", ".hpp", ".rs", ".go", ".ts", ".tsx", ".js", ".jsx", ".kt", ".kts", ".java"}:
        if ext in {".kt", ".kts"}:
            pat = re.compile(r"^\s*(?:public|private|internal|open|abstract|data|sealed|suspend|override|\s)*(?:class|interface|object|fun)\s+([A-Za-z_][A-Za-z0-9_]*)")
        elif ext == ".java":
            pat = re.compile(r"^\s*(?:public|private|protected|static|final|abstract|\s)*(?:class|interface|enum)\s+([A-Za-z_][A-Za-z0-9_]*)")
        else:
            pat = re.compile(
                r"^\s*(?:export\s+)?(?:async\s+)?(?:pub\s+)?(?:fn|func|class|struct|function|def)\s+([A-Za-z_][A-Za-z0-9_]*)"
            )
        for ln_no, line in enumerate(text.splitlines(), 1):
            if m := pat.match(line):
                out.append((m.group(1), "symbol", line.strip()[:90], ln_no, ln_no, ""))
                if len(out) >= 60:
                    break
    return out


class BaymaxKnowledgeBase:
    """Persistent hybrid FTS5 + quantized vector knowledge base on disk."""

    def __init__(self, db_path: Path | None = None) -> None:
        default_db = Path(os.environ.get("BAYMAX_MEMORY_DIR", str(Path.home() / ".baymax"))).expanduser() / "kb.db"
        self.db_path = (db_path or default_db).expanduser().resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
        self._init_schema()

    @contextlib.contextmanager
    def _connect(self):
        conn = sqlite3.connect(str(self.db_path), timeout=5.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA synchronous=NORMAL")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    path TEXT PRIMARY KEY,
                    mtime REAL NOT NULL,
                    size INTEGER NOT NULL,
                    title TEXT NOT NULL,
                    source_kind TEXT NOT NULL,
                    content_hash TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS chunks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    doc_path TEXT NOT NULL,
                    chunk_idx INTEGER NOT NULL,
                    start_line INTEGER NOT NULL,
                    end_line INTEGER NOT NULL,
                    title TEXT NOT NULL,
                    source_kind TEXT NOT NULL,
                    content TEXT NOT NULL,
                    vec BLOB NOT NULL
                );
                CREATE TABLE IF NOT EXISTS symbols (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    doc_path TEXT NOT NULL,
                    name TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    signature TEXT NOT NULL,
                    start_line INTEGER NOT NULL,
                    end_line INTEGER NOT NULL,
                    doc TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_symbols_doc ON symbols(doc_path);
                CREATE INDEX IF NOT EXISTS idx_symbols_name ON symbols(name);
                CREATE INDEX IF NOT EXISTS idx_chunks_doc_path ON chunks(doc_path);
                CREATE INDEX IF NOT EXISTS idx_chunks_kind ON chunks(source_kind);
                CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                    title,
                    doc_path,
                    content,
                    content='chunks',
                    content_rowid='id',
                    tokenize="porter unicode61 separators '_.-'"
                );
                CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
                    INSERT INTO chunks_fts(rowid, title, doc_path, content)
                    VALUES (new.id, new.title, new.doc_path, new.content);
                END;
                CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
                    INSERT INTO chunks_fts(chunks_fts, rowid, title, doc_path, content)
                    VALUES ('delete', old.id, old.title, old.doc_path, old.content);
                END;
                CREATE TRIGGER IF NOT EXISTS chunks_au AFTER UPDATE ON chunks BEGIN
                    INSERT INTO chunks_fts(chunks_fts, rowid, title, doc_path, content)
                    VALUES ('delete', old.id, old.title, old.doc_path, old.content);
                    INSERT INTO chunks_fts(rowid, title, doc_path, content)
                    VALUES (new.id, new.title, new.doc_path, new.content);
                END;
                CREATE TABLE IF NOT EXISTS web_search_cache (
                    cache_key TEXT PRIMARY KEY,
                    expires_at REAL NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS web_page_cache (
                    url TEXT PRIMARY KEY,
                    expires_at REAL NOT NULL,
                    status_code INTEGER NOT NULL,
                    title TEXT NOT NULL,
                    domain TEXT NOT NULL,
                    content_hash TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS web_ref_map (
                    ref_id TEXT PRIMARY KEY,
                    url TEXT NOT NULL,
                    title TEXT NOT NULL,
                    domain TEXT NOT NULL,
                    created_at REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_web_search_exp ON web_search_cache(expires_at);
                CREATE INDEX IF NOT EXISTS idx_web_page_exp ON web_page_cache(expires_at);
                CREATE TABLE IF NOT EXISTS ccr_blobs (
                    ref_id TEXT PRIMARY KEY,
                    tool_name TEXT NOT NULL,
                    sha256 TEXT NOT NULL,
                    orig_chars INTEGER NOT NULL,
                    raw_text TEXT NOT NULL,
                    created_at REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_ccr_created ON ccr_blobs(created_at);
                """
            )
            row = conn.execute(
                "SELECT sql FROM sqlite_master WHERE type='table' AND name='chunks_fts'"
            ).fetchone()
            fts_sql = str(row["sql"] or "") if row else ""
            if fts_sql and "separators" not in fts_sql:
                conn.executescript(
                    """
                    DROP TRIGGER IF EXISTS chunks_ai;
                    DROP TRIGGER IF EXISTS chunks_ad;
                    DROP TRIGGER IF EXISTS chunks_au;
                    DROP TABLE IF EXISTS chunks_fts;
                    CREATE VIRTUAL TABLE chunks_fts USING fts5(
                        title,
                        doc_path,
                        content,
                        content='chunks',
                        content_rowid='id',
                        tokenize="porter unicode61 separators '_.-'"
                    );
                    CREATE TRIGGER chunks_ai AFTER INSERT ON chunks BEGIN
                        INSERT INTO chunks_fts(rowid, title, doc_path, content)
                        VALUES (new.id, new.title, new.doc_path, new.content);
                    END;
                    CREATE TRIGGER chunks_ad AFTER DELETE ON chunks BEGIN
                        INSERT INTO chunks_fts(chunks_fts, rowid, title, doc_path, content)
                        VALUES ('delete', old.id, old.title, old.doc_path, old.content);
                    END;
                    CREATE TRIGGER chunks_au AFTER UPDATE ON chunks BEGIN
                        INSERT INTO chunks_fts(chunks_fts, rowid, title, doc_path, content)
                        VALUES ('delete', old.id, old.title, old.doc_path, old.content);
                        INSERT INTO chunks_fts(rowid, title, doc_path, content)
                        VALUES (new.id, new.title, new.doc_path, new.content);
                    END;
                    INSERT INTO chunks_fts(chunks_fts) VALUES('rebuild');
                    """
                )

    @staticmethod
    def _write_doc_in_conn(
        conn: sqlite3.Connection,
        fp: Path,
        text: str,
        mtime: float,
        size: int,
        chash: str,
        source_kind: str,
        now_iso: str,
        *,
        embed_code: bool = False,
    ) -> None:
        p_str = str(fp)
        title = fp.name
        chunks = _chunk_file_lines(text)
        symbols = _extract_symbols(fp, text)
        is_code = fp.suffix.lower() in _CODE_FILE_EXTS or source_kind in {"workspace", "code"}
        compute_vec = bool(embed_code or not is_code)
        conn.execute("DELETE FROM chunks WHERE doc_path = ?", (p_str,))
        conn.execute("DELETE FROM symbols WHERE doc_path = ?", (p_str,))
        conn.execute(
            "INSERT OR REPLACE INTO documents(path, mtime, size, title, source_kind, content_hash, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (p_str, mtime, size, title, source_kind, chash, now_iso),
        )
        for c_idx, (s_ln, e_ln, body) in enumerate(chunks):
            vec_blob = _embed_text(f"{title}\n{body}") if compute_vec else b""
            conn.execute(
                "INSERT INTO chunks(doc_path, chunk_idx, start_line, end_line, title, source_kind, content, vec) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (p_str, c_idx, s_ln, e_ln, title, source_kind, body, vec_blob),
            )
        for s_name, s_kind, s_sig, s_ln, e_ln, s_doc in symbols:
            conn.execute(
                "INSERT INTO symbols(doc_path, name, kind, signature, start_line, end_line, doc) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (p_str, s_name, s_kind, s_sig, s_ln, e_ln, s_doc),
            )

    def index_file(self, target: Path, *, source_kind: str = "workspace", embed_code: bool = False) -> bool:
        """Micro-refresh a single file's FTS5 chunks and AST symbols immediately after an edit (<2ms)."""
        resolved = target.expanduser().resolve()
        if not resolved.is_file():
            return False
        text = _read_indexable_text(resolved)
        if text is None:
            return False
        try:
            st = resolved.stat()
        except OSError:
            return False
        mtime = round(float(st.st_mtime), 4)
        size = int(st.st_size)
        chash = hashlib.blake2b(text.encode("utf-8", errors="replace"), digest_size=12).hexdigest()
        now_iso = time.strftime("%Y-%m-%dT%H:%M:%S")
        with self._connect() as conn:
            self._write_doc_in_conn(
                conn,
                resolved,
                text,
                mtime,
                size,
                chash,
                source_kind,
                now_iso,
                embed_code=embed_code,
            )
        return True

    def index_path(
        self,
        target: Path,
        *,
        source_kind: str = "workspace",
        max_files: int = 2500,
        embed_code: bool = False,
    ) -> dict[str, Any]:
        """Incrementally index changed files under `target` (file or directory)."""
        t0 = time.perf_counter()
        resolved = target.expanduser().resolve()
        if not resolved.exists():
            return {"ok": False, "error": f"Path not found: {resolved}", "indexed": 0, "skipped": 0, "removed": 0}

        files: list[Path] = []
        if resolved.is_file():
            files.append(resolved)
        else:
            for root_str, dirnames, filenames in os.walk(resolved):
                dirnames[:] = [d for d in dirnames if d not in _INDEX_SKIP_DIRS and not d.startswith(".")]
                for fn in sorted(filenames):
                    files.append(Path(root_str) / fn)
                    if len(files) >= max_files:
                        break
                if len(files) >= max_files:
                    break

        indexed = 0
        skipped = 0
        removed = 0
        now_iso = time.strftime("%Y-%m-%dT%H:%M:%S")
        seen_paths: set[str] = set()

        with self._connect() as conn:
            existing = {
                row["path"]: (float(row["mtime"]), int(row["size"]), str(row["content_hash"]))
                for row in conn.execute("SELECT path, mtime, size, content_hash FROM documents WHERE source_kind = ?", (source_kind,))
            }

            for fp in files:
                p_str = str(fp)
                try:
                    st = fp.stat()
                except OSError:
                    continue
                mtime = round(float(st.st_mtime), 4)
                size = int(st.st_size)
                prev = existing.get(p_str)
                if prev is not None and abs(prev[0] - mtime) < 1e-3 and prev[1] == size:
                    seen_paths.add(p_str)
                    skipped += 1
                    continue

                text = _read_indexable_text(fp)
                if text is None:
                    continue
                seen_paths.add(p_str)
                chash = hashlib.blake2b(text.encode("utf-8", errors="replace"), digest_size=12).hexdigest()
                if prev is not None and prev[2] == chash:
                    conn.execute("UPDATE documents SET mtime=?, size=?, updated_at=? WHERE path=?", (mtime, size, now_iso, p_str))
                    skipped += 1
                    continue

                self._write_doc_in_conn(
                    conn, fp, text, mtime, size, chash, source_kind, now_iso, embed_code=embed_code
                )
                indexed += 1

            prefix_slash = str(resolved) + ("/" if resolved.is_dir() else "")
            for old_p in list(existing):
                belongs = old_p == str(resolved) or (resolved.is_dir() and old_p.startswith(prefix_slash))
                if belongs and old_p not in seen_paths:
                    conn.execute("DELETE FROM chunks WHERE doc_path = ?", (old_p,))
                    conn.execute("DELETE FROM symbols WHERE doc_path = ?", (old_p,))
                    conn.execute("DELETE FROM documents WHERE path = ?", (old_p,))
                    removed += 1

            total_chunks = int(conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])

        db_mb = round(self.db_path.stat().st_size / (1024 * 1024), 2) if self.db_path.exists() else 0.0
        return {
            "ok": True,
            "target": str(resolved),
            "source_kind": source_kind,
            "indexed": indexed,
            "skipped": skipped,
            "removed": removed,
            "total_chunks": total_chunks,
            "db_mb": db_mb,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }

    def upsert_episode(
        self,
        *,
        title: str,
        problem: str,
        fix: str,
        files: list[str] | None = None,
        tags: list[str] | None = None,
    ) -> dict[str, Any]:
        """Store or update a distilled problem -> fix workflow episode inside `kb.db`."""
        clean_title = " ".join(title.split())[:120] or "Solved workflow"
        slug = re.sub(r"[^a-z0-9]+", "-", clean_title.lower()).strip("-")[:48]
        digest = hashlib.blake2b(clean_title.encode("utf-8"), digest_size=4).hexdigest()
        doc_path = f"episode://{slug}-{digest}"
        now_iso = time.strftime("%Y-%m-%dT%H:%M:%S")
        file_line = ", ".join(files[:8]) if files else ""
        tag_line = ", ".join(tags[:8]) if tags else ""
        body_parts = [f"Title: {clean_title}", f"Problem: {problem.strip()[:400]}", f"Fix: {fix.strip()[:900]}"]
        if file_line:
            body_parts.append(f"Files: {file_line}")
        if tag_line:
            body_parts.append(f"Tags: {tag_line}")
        body = "\n".join(body_parts)
        chash = hashlib.blake2b(body.encode("utf-8"), digest_size=12).hexdigest()
        vec_blob = _embed_text(body)

        with self._connect() as conn:
            conn.execute("DELETE FROM chunks WHERE doc_path = ?", (doc_path,))
            conn.execute(
                "INSERT OR REPLACE INTO documents(path, mtime, size, title, source_kind, content_hash, updated_at) "
                "VALUES (?, ?, ?, ?, 'episodic', ?, ?)",
                (doc_path, time.time(), len(body), clean_title, chash, now_iso),
            )
            conn.execute(
                "INSERT INTO chunks(doc_path, chunk_idx, start_line, end_line, title, source_kind, content, vec) "
                "VALUES (?, 0, 1, ?, ?, 'episodic', ?, ?)",
                (doc_path, body.count("\n") + 1, clean_title, body, vec_blob),
            )
        return {"path": doc_path, "title": clean_title, "source_kind": "episodic"}

    def search(
        self,
        query: str,
        *,
        limit: int = 5,
        source_kind: str | None = None,
    ) -> list[dict[str, Any]]:
        """Hybrid BM25 (SQLite FTS5) + 256-d vector cosine search merged via Reciprocal Rank Fusion."""
        clean_q = (query or "").strip()
        if not clean_q:
            return []
        top_k = max(1, min(10, int(limit or 5)))

        fts_expr = _fts5_query_expr(clean_q)
        use_vectors = source_kind not in {"workspace", "code"}
        q_vec = _embed_float(clean_q) if use_vectors else []

        fts_ranks: dict[int, int] = {}
        vec_scored: list[tuple[float, int]] = []
        rows_by_id: dict[int, sqlite3.Row] = {}

        with self._connect() as conn:
            if fts_expr:
                sql = (
                    "SELECT c.id, c.doc_path, c.start_line, c.end_line, c.title, c.source_kind, c.content, "
                    "bm25(chunks_fts) AS bm "
                    "FROM chunks_fts JOIN chunks c ON c.id = chunks_fts.rowid "
                    "WHERE chunks_fts MATCH ? "
                )
                params: list[Any] = [fts_expr]
                if source_kind and source_kind != "all":
                    sql += "AND c.source_kind = ? "
                    params.append(source_kind)
                sql += "ORDER BY bm LIMIT 25"
                try:
                    for rank, row in enumerate(conn.execute(sql, params), 1):
                        cid = int(row["id"])
                        fts_ranks[cid] = rank
                        rows_by_id[cid] = row
                except sqlite3.OperationalError:
                    pass

            if use_vectors:
                v_sql = (
                    "SELECT id, doc_path, start_line, end_line, title, source_kind, content, vec "
                    "FROM chunks WHERE length(vec) = ?"
                )
                v_params: list[Any] = [_VECTOR_DIM]
                if source_kind and source_kind != "all":
                    v_sql += " AND source_kind = ?"
                    v_params.append(source_kind)
                for row in conn.execute(v_sql, v_params):
                    sim = _cosine_int8(q_vec, bytes(row["vec"]))
                    if sim > 0.05:
                        cid = int(row["id"])
                        vec_scored.append((sim, cid))
                        if cid not in rows_by_id:
                            rows_by_id[cid] = row

        vec_scored.sort(key=lambda item: item[0], reverse=True)
        vec_ranks: dict[int, int] = {cid: rank for rank, (_sim, cid) in enumerate(vec_scored[:25], 1)}

        all_ids = set(fts_ranks) | set(vec_ranks)
        if not all_ids:
            return []

        fused: list[tuple[float, int]] = []
        for cid in all_ids:
            score = 0.0
            if cid in fts_ranks:
                score += 1.0 / (30.0 + fts_ranks[cid])
            if cid in vec_ranks:
                score += 1.0 / (30.0 + vec_ranks[cid])
            fused.append((score, cid))
        fused.sort(key=lambda x: x[0], reverse=True)

        results: list[dict[str, Any]] = []
        for score, cid in fused[:top_k]:
            row = rows_by_id[cid]
            text = str(row["content"] or "").strip()
            snippet = text if len(text) <= 360 else text[:357] + "..."
            results.append(
                {
                    "path": str(row["doc_path"]),
                    "title": str(row["title"]),
                    "source_kind": str(row["source_kind"]),
                    "lines": f"{int(row['start_line'])}-{int(row['end_line'])}",
                    "score": round(score, 4),
                    "snippet": snippet,
                }
            )
        return results

    def repo_map(
        self,
        root: Path,
        *,
        query: str = "",
        max_files: int = 35,
        max_chars: int = 3400,
        auto_index: bool = True,
    ) -> dict[str, Any]:
        """Return a compact AST symbol map (`file -> classes/functions [L..]`) optionally auto-indexing `root`."""
        resolved = root.expanduser().resolve()
        prefix = str(resolved) + ("/" if resolved.is_dir() else "")
        with self._connect() as conn:
            doc_cnt = int(
                conn.execute("SELECT COUNT(*) FROM documents WHERE path = ? OR path LIKE ?", (str(resolved), prefix + "%")).fetchone()[0]
            )
        if doc_cnt == 0:
            if not auto_index or not resolved.exists():
                return {
                    "root": str(resolved),
                    "files_mapped": 0,
                    "total_symbol_files": 0,
                    "map": "(no indexed code symbols found)",
                }
            self.index_path(resolved)

        terms = [t.lower() for t in re.findall(r"[A-Za-z0-9_]{2,}", query or "")]
        rows_by_doc: dict[str, list[dict[str, Any]]] = {}
        with self._connect() as conn:
            q_sql = (
                "SELECT doc_path, name, kind, signature, start_line FROM symbols "
                "WHERE doc_path = ? OR doc_path LIKE ? ORDER BY doc_path, start_line"
            )
            for row in conn.execute(q_sql, (str(resolved), prefix + "%")):
                dp = str(row["doc_path"])
                rows_by_doc.setdefault(dp, []).append(
                    {
                        "name": str(row["name"]),
                        "kind": str(row["kind"]),
                        "signature": str(row["signature"]),
                        "line": int(row["start_line"]),
                    }
                )

        def _rank_doc(dp: str, syms: list[dict[str, Any]]) -> tuple[int, int, str]:
            rel = dp[len(prefix) :] if dp.startswith(prefix) else Path(dp).name
            hit_score = 0
            if terms:
                hay = (rel + " " + " ".join(s["signature"] for s in syms)).lower()
                hit_score = sum(1 for t in terms if t in hay)
            is_test = 1 if ("test" in rel.lower()) else 0
            return (-hit_score, is_test, rel)

        ordered = sorted(rows_by_doc.items(), key=lambda kv: _rank_doc(kv[0], kv[1]))
        lines_out: list[str] = []
        used = 0
        files_included = 0
        for dp, syms in ordered[: max(1, max_files)]:
            if terms and _rank_doc(dp, syms)[0] == 0 and files_included >= 6:
                continue
            rel = dp[len(prefix) :] if dp.startswith(prefix) else Path(dp).name
            picked = [
                s
                for s in syms
                if (not terms) or any(t in s["signature"].lower() for t in terms)
            ] or syms
            sig_str = ", ".join(f"{s['signature']} [L{s['line']}]" for s in picked[:10])
            if len(picked) > 10:
                sig_str += f" (+{len(picked) - 10} more)"
            entry = f"{rel}: {sig_str}"
            if used + len(entry) + 1 > max_chars and lines_out:
                break
            lines_out.append(entry)
            used += len(entry) + 1
            files_included += 1

        return {
            "root": str(resolved),
            "files_mapped": files_included,
            "total_symbol_files": len(rows_by_doc),
            "map": "\n".join(lines_out) if lines_out else "(no indexed code symbols found)",
        }

    def get_web_search_cache(self, cache_key: str) -> list[dict[str, Any]] | None:
        now = time.time()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT expires_at, payload_json FROM web_search_cache WHERE cache_key = ?",
                (cache_key,),
            ).fetchone()
            if not row:
                return None
            if float(row["expires_at"]) <= now:
                conn.execute("DELETE FROM web_search_cache WHERE cache_key = ?", (cache_key,))
                return None
            try:
                data = json.loads(str(row["payload_json"]))
            except ValueError:
                return None
            return data if isinstance(data, list) else None

    def put_web_search_cache(self, cache_key: str, hits: list[dict[str, Any]], *, ttl_s: float = 900.0) -> None:
        if not cache_key or not hits:
            return
        now = time.time()
        blob = json.dumps(hits, ensure_ascii=False, separators=(",", ":"))
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO web_search_cache(cache_key, expires_at, payload_json, created_at) VALUES (?, ?, ?, ?)",
                (cache_key, now + max(10.0, float(ttl_s)), blob, now),
            )
            conn.execute("DELETE FROM web_search_cache WHERE expires_at <= ?", (now,))
            cnt = int(conn.execute("SELECT COUNT(*) FROM web_search_cache").fetchone()[0])
            if cnt > 200:
                conn.execute(
                    "DELETE FROM web_search_cache WHERE cache_key IN ("
                    "SELECT cache_key FROM web_search_cache ORDER BY created_at ASC LIMIT ?)",
                    (cnt - 200,),
                )

    def get_web_page_cache(self, url: str) -> dict[str, Any] | None:
        key = str(url or "").strip().rstrip("/")
        if not key:
            return None
        now = time.time()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT expires_at, payload_json FROM web_page_cache WHERE url = ?",
                (key,),
            ).fetchone()
            if not row:
                return None
            if float(row["expires_at"]) <= now:
                conn.execute("DELETE FROM web_page_cache WHERE url = ?", (key,))
                return None
            try:
                data = json.loads(str(row["payload_json"]))
            except ValueError:
                return None
            return data if isinstance(data, dict) else None

    def put_web_page_cache(
        self,
        url: str,
        page: dict[str, Any],
        *,
        ttl_s: float = 86400.0,
        allow_error: bool = False,
    ) -> None:
        key = str(url or "").strip().rstrip("/")
        if not key or not isinstance(page, dict):
            return
        status_code = int(page.get("status_code") or 0)
        if not allow_error and (status_code >= 400 or status_code == 0):
            return
        content = str(page.get("content") or "")
        chash = hashlib.blake2b(content.encode("utf-8", errors="replace"), digest_size=8).hexdigest()
        now = time.time()
        blob = json.dumps(page, ensure_ascii=False, separators=(",", ":"))
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO web_page_cache(url, expires_at, status_code, title, domain, content_hash, payload_json, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    key,
                    now + max(30.0, float(ttl_s)),
                    status_code,
                    str(page.get("title") or "")[:200],
                    str(page.get("domain") or "")[:120],
                    chash,
                    blob,
                    now,
                ),
            )
            conn.execute("DELETE FROM web_page_cache WHERE expires_at <= ?", (now,))
            cnt = int(conn.execute("SELECT COUNT(*) FROM web_page_cache").fetchone()[0])
            if cnt > 250:
                conn.execute(
                    "DELETE FROM web_page_cache WHERE url IN ("
                    "SELECT url FROM web_page_cache ORDER BY created_at ASC LIMIT ?)",
                    (cnt - 250,),
                )

    def register_web_ref(self, url: str, *, title: str = "", domain: str = "") -> str:
        clean_u = str(url or "").strip()
        digest = hashlib.blake2b(clean_u.encode("utf-8", errors="replace"), digest_size=4).hexdigest()
        ref_id = f"ref:web:{digest}"
        now = time.time()
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO web_ref_map(ref_id, url, title, domain, created_at) VALUES (?, ?, ?, ?, ?)",
                (ref_id, clean_u, title[:180], domain[:120], now),
            )
            cnt = int(conn.execute("SELECT COUNT(*) FROM web_ref_map").fetchone()[0])
            if cnt > 500:
                conn.execute(
                    "DELETE FROM web_ref_map WHERE ref_id IN ("
                    "SELECT ref_id FROM web_ref_map ORDER BY created_at ASC LIMIT ?)",
                    (cnt - 500,),
                )
        return ref_id

    def resolve_web_ref(self, ref_id: str) -> str | None:
        key = str(ref_id or "").strip()
        if not key:
            return None
        with self._connect() as conn:
            row = conn.execute("SELECT url FROM web_ref_map WHERE ref_id = ?", (key,)).fetchone()
            return str(row["url"]) if row else None

    def index_web_page(self, url: str, title: str, text: str) -> int:
        """Store clean extracted web page text in FTS5 (`source_kind='web'`) for offline recall."""
        clean_u = str(url or "").strip().rstrip("/")
        body = (text or "").strip()
        if not clean_u or len(body) < 80:
            return 0
        clipped = body[:24000]
        chash = hashlib.blake2b(clipped.encode("utf-8", errors="replace"), digest_size=8).hexdigest()
        now_iso = time.strftime("%Y-%m-%dT%H:%M:%S")
        chunks = _chunk_file_lines(clipped)
        if not chunks:
            return 0
        with self._connect() as conn:
            old = conn.execute("SELECT content_hash FROM documents WHERE path = ?", (clean_u,)).fetchone()
            if old and str(old["content_hash"]) == chash:
                return 0
            conn.execute("DELETE FROM chunks WHERE doc_path = ?", (clean_u,))
            conn.execute(
                "INSERT OR REPLACE INTO documents(path, mtime, size, title, source_kind, content_hash, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (clean_u, time.time(), len(clipped), (title or clean_u)[:180], "web", chash, now_iso),
            )
            for c_idx, (s_ln, e_ln, cbody) in enumerate(chunks[:20]):
                vec_blob = _embed_text(f"{title}\n{cbody}")
                conn.execute(
                    "INSERT INTO chunks(doc_path, chunk_idx, start_line, end_line, title, source_kind, content, vec) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (clean_u, c_idx, s_ln, e_ln, (title or clean_u)[:180], "web", cbody, vec_blob),
                )
        return min(len(chunks), 20)

    def put_ccr_blob(
        self,
        ref_id: str,
        tool_name: str,
        raw_text: str,
        sha256: str,
        *,
        max_blobs: int = 500,
        max_total_bytes: int = 32 * 1024 * 1024,
    ) -> str:
        """Persist raw unmodified tool output for Headroom CCR retrieval & Claim Ledger."""
        rid = (ref_id or "").strip()
        if not rid or raw_text == "":
            raise ValueError("ref_id and raw_text must be non-empty")
        if max_blobs <= 0:
            return rid
        now = time.time()
        with self._connect() as conn:
            existing = conn.execute("SELECT sha256 FROM ccr_blobs WHERE ref_id = ?", (rid,)).fetchone()
            if existing and str(existing["sha256"]) != sha256:
                rid = f"ccr:{sha256[:16]}"
            conn.execute(
                "INSERT OR REPLACE INTO ccr_blobs(ref_id, tool_name, sha256, orig_chars, raw_text, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (rid, tool_name[:64], sha256, len(raw_text), raw_text, now),
            )
            cnt = int(conn.execute("SELECT COUNT(*) FROM ccr_blobs").fetchone()[0])
            if cnt > max_blobs:
                drop_n = cnt - max_blobs
                conn.execute(
                    "DELETE FROM ccr_blobs WHERE ref_id IN ("
                    "SELECT ref_id FROM ccr_blobs ORDER BY created_at ASC LIMIT ?)",
                    (drop_n,),
                )
            total_bytes = int(conn.execute("SELECT COALESCE(SUM(orig_chars), 0) FROM ccr_blobs").fetchone()[0])
            if total_bytes > max_total_bytes:
                rows = conn.execute(
                    "SELECT ref_id, orig_chars FROM ccr_blobs ORDER BY created_at ASC"
                ).fetchall()
                to_drop: list[str] = []
                for row in rows:
                    if total_bytes <= max_total_bytes or str(row["ref_id"]) == rid:
                        break
                    to_drop.append(str(row["ref_id"]))
                    total_bytes -= int(row["orig_chars"])
                if to_drop:
                    conn.executemany("DELETE FROM ccr_blobs WHERE ref_id = ?", [(x,) for x in to_drop])
        return rid

    def get_ccr_blob(self, ref_id: str) -> str | None:
        with self._connect() as conn:
            row = conn.execute("SELECT raw_text FROM ccr_blobs WHERE ref_id = ?", (ref_id.strip(),)).fetchone()
        return str(row["raw_text"]) if row else None

    def query_ccr_blob(
        self,
        ref_id: str,
        *,
        query: str = "",
        start_line: int | None = None,
        end_line: int | None = None,
        max_chars: int = 2000,
    ) -> dict[str, Any]:
        raw = self.get_ccr_blob(ref_id)
        if raw is None:
            return {"ok": False, "ref_id": ref_id, "error": f"No cached blob for {ref_id!r}"}
        lines = raw.splitlines()
        total = len(lines)
        q = (query or "").strip()
        if q:
            terms = [t.lower() for t in q.split() if t.strip()]
            matched: list[str] = []
            match_count = 0
            truncated_hit = False
            used = 0
            for idx, ln in enumerate(lines, 1):
                low = ln.lower()
                if any(t in low for t in terms):
                    entry = f"{idx}: {ln}"
                    if used + len(entry) + 1 > max_chars:
                        truncated_hit = True
                        break
                    matched.append(entry)
                    match_count += 1
                    used += len(entry) + 1
            if truncated_hit:
                matched.append("... [truncated]")
            return {
                "ok": True,
                "ref_id": ref_id,
                "total_lines": total,
                "query": q,
                "matches": match_count,
                "content": "\n".join(matched) if matched else "(no matching lines)",
            }
        if total == 0:
            return {
                "ok": True,
                "ref_id": ref_id,
                "total_lines": 0,
                "start_line": 0,
                "end_line": 0,
                "content": "",
            }
        try:
            s_raw = 1 if start_line is None else int(start_line)
            e_raw = (s_raw + 119) if end_line is None else int(end_line)
        except (TypeError, ValueError):
            return {"ok": False, "ref_id": ref_id, "error": "start_line and end_line must be integers"}
        s = max(1, min(total, s_raw))
        e = max(1, min(total, e_raw))
        if e < s:
            s, e = e, s
        body = "\n".join(f"{i}: {lines[i - 1]}" for i in range(s, e + 1))
        if len(body) > max_chars:
            body = body[:max_chars] + "\n... [truncated; pass smaller start_line/end_line or query]"
        return {
            "ok": True,
            "ref_id": ref_id,
            "total_lines": total,
            "start_line": s,
            "end_line": e,
            "content": body,
        }

    def stats(self) -> dict[str, Any]:
        with self._connect() as conn:
            docs = int(conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0])
            chunks = int(conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])
            symbols = int(conn.execute("SELECT COUNT(*) FROM symbols").fetchone()[0])
            episodes = int(conn.execute("SELECT COUNT(*) FROM documents WHERE source_kind = 'episodic'").fetchone()[0])
            cached_searches = int(conn.execute("SELECT COUNT(*) FROM web_search_cache").fetchone()[0])
            cached_pages = int(conn.execute("SELECT COUNT(*) FROM web_page_cache").fetchone()[0])
            ccr_count = int(conn.execute("SELECT COUNT(*) FROM ccr_blobs").fetchone()[0])
            vec_bytes = int(conn.execute("SELECT COALESCE(SUM(length(vec)), 0) FROM chunks").fetchone()[0])
            code_vec_bytes = int(
                conn.execute(
                    "SELECT COALESCE(SUM(length(vec)), 0) FROM chunks WHERE source_kind IN ('workspace', 'code')"
                ).fetchone()[0]
            )
        db_mb = round(self.db_path.stat().st_size / (1024 * 1024), 2) if self.db_path.exists() else 0.0
        return {
            "documents": docs,
            "chunks": chunks,
            "symbols": symbols,
            "episodes": episodes,
            "cached_searches": cached_searches,
            "cached_pages": cached_pages,
            "ccr_blobs": ccr_count,
            "vec_bytes": vec_bytes,
            "code_vec_bytes": code_vec_bytes,
            "db_mb": db_mb,
        }
