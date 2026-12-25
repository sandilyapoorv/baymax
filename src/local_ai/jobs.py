"""Live streaming subprocess runner, idle watchdog, background job manager, and KDE progress popups."""

from __future__ import annotations

import asyncio
import contextlib
import os
import re
import shutil
import signal
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

_ANSI_ESC_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]|\x1b\][^\x07]*\x07")
_PCT_RE = re.compile(r"(?<!\d)(\d{1,3})(?:\.\d+)?%")


def clean_terminal_line(raw: str) -> str:
    """Strip ANSI control codes and surrounding carriage returns cleanly."""
    return _ANSI_ESC_RE.sub("", raw or "").strip()


def extract_progress_pct(line: str) -> int | None:
    """Extract bounded percentage `0..100` from a CLI progress line if present."""
    matches = _PCT_RE.findall(line or "")
    if not matches:
        return None
    try:
        pct = int(matches[-1])
    except ValueError:
        return None
    return pct if 0 <= pct <= 100 else None


async def _terminate_process_group(proc: asyncio.subprocess.Process) -> None:
    """Cleanly terminate a subprocess and its process group without leaving orphans."""
    if proc.returncode is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError, OSError):
        with contextlib.suppress(ProcessLookupError, OSError):
            proc.terminate()
    try:
        await asyncio.wait_for(proc.wait(), timeout=0.9)
    except (TimeoutError, asyncio.TimeoutError):
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError, OSError):
            with contextlib.suppress(ProcessLookupError, OSError):
                proc.kill()
        with contextlib.suppress(Exception):
            await proc.wait()


async def stream_subprocess(
    argv: list[str],
    cwd: Path,
    *,
    timeout_s: float = 120.0,
    idle_timeout_s: float = 120.0,
    on_line: Callable[[str, bool], Any] | None = None,
    proc_holder: dict[str, Any] | None = None,
) -> tuple[int, str, str, str | None]:
    """Run subprocess with concurrent stdout/stderr streaming, CR progress capture, and idle watchdog.

    Returns `(exit_code, stdout_text, stderr_text, timeout_reason)`.
    """
    proc = await asyncio.create_subprocess_exec(
        *argv,
        cwd=str(cwd),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        start_new_session=True,
    )
    if proc_holder is not None:
        proc_holder["proc"] = proc

    t_start = time.monotonic()
    last_activity = t_start
    stdout_chunks: list[str] = []
    stderr_chunks: list[str] = []
    timeout_reason: str | None = None

    async def _pump(stream: asyncio.StreamReader | None, sink: list[str], is_err: bool) -> None:
        nonlocal last_activity
        if stream is None:
            return
        pending = ""
        while True:
            chunk = await stream.read(2048)
            if not chunk:
                if pending:
                    cleaned = clean_terminal_line(pending)
                    if cleaned and on_line is not None:
                        on_line(cleaned, is_err)
                break
            last_activity = time.monotonic()
            text = chunk.decode("utf-8", errors="replace")
            sink.append(text)
            pending += text
            while "\n" in pending or "\r" in pending:
                ni = pending.find("\n")
                ri = pending.find("\r")
                if ni != -1 and (ri == -1 or ni < ri):
                    seg, pending = pending[:ni], pending[ni + 1 :]
                else:
                    seg, pending = pending[:ri], pending[ri + 1 :]
                cleaned = clean_terminal_line(seg)
                if cleaned and on_line is not None:
                    on_line(cleaned, is_err)

    async def _watchdog() -> None:
        nonlocal timeout_reason
        while proc.returncode is None:
            await asyncio.sleep(0.35)
            if proc.returncode is not None:
                return
            now = time.monotonic()
            if now - t_start > timeout_s:
                timeout_reason = f"max duration {int(timeout_s)}s exceeded"
                await _terminate_process_group(proc)
                return
            if now - last_activity > idle_timeout_s:
                timeout_reason = f"no output for {int(idle_timeout_s)}s (idle watchdog)"
                await _terminate_process_group(proc)
                return

    wait_task = asyncio.create_task(proc.wait())
    dog_task = asyncio.create_task(_watchdog())
    p_out = asyncio.create_task(_pump(proc.stdout, stdout_chunks, False))
    p_err = asyncio.create_task(_pump(proc.stderr, stderr_chunks, True))
    try:
        await asyncio.gather(wait_task, p_out, p_err)
    except asyncio.CancelledError:
        await _terminate_process_group(proc)
        for t in (dog_task, wait_task, p_out, p_err):
            t.cancel()
        raise
    finally:
        dog_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await dog_task

    return int(proc.returncode or 0), "".join(stdout_chunks), "".join(stderr_chunks), timeout_reason


class DesktopPopupNotifier:
    """Replaceable KDE/FreeDesktop notification popup with live percentage bar via `notify-send`."""

    def __init__(self, *, enabled: bool | None = None, app_name: str = "Baymax ♥") -> None:
        self.app_name = app_name
        self._notify_bin = shutil.which("notify-send")
        if enabled is not None:
            self.enabled = enabled
        else:
            has_display = bool(os.environ.get("WAYLAND_DISPLAY") or os.environ.get("DISPLAY"))
            opted_out = os.environ.get("BAYMAX_POPUPS", "1").strip() == "0"
            in_pytest = "PYTEST_CURRENT_TEST" in os.environ
            self.enabled = bool(self._notify_bin and has_display and not opted_out and not in_pytest)
        self._last_sent: dict[str, float] = {}
        self._last_pct: dict[str, int | None] = {}

    async def notify(
        self,
        job_id: str,
        title: str,
        body: str,
        *,
        existing_id: int | None = None,
        progress_pct: int | None = None,
        urgency: str = "normal",
        force: bool = False,
    ) -> int | None:
        """Create or update a single replaceable popup notification; return its integer ID."""
        if not self.enabled or not self._notify_bin:
            return existing_id
        now = time.monotonic()
        prev_t = self._last_sent.get(job_id, 0.0)
        prev_pct = self._last_pct.get(job_id)
        pct_jump = progress_pct is not None and (prev_pct is None or abs(progress_pct - prev_pct) >= 5)
        if not force and existing_id is not None and (now - prev_t) < 1.5 and not pct_jump:
            return existing_id

        cmd = [
            self._notify_bin,
            "-a",
            self.app_name,
            "-u",
            urgency,
            "-p",
        ]
        if existing_id is not None and existing_id > 0:
            cmd.extend(["-r", str(existing_id)])
        if progress_pct is not None:
            cmd.extend(["-h", f"int:value:{max(0, min(100, int(progress_pct)))}"])
        if urgency == "normal":
            cmd.extend(["-t", "6000"])
        cmd.extend([title[:90], body[:220]])

        self._last_sent[job_id] = now
        self._last_pct[job_id] = progress_pct
        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
            )
            out_b, _ = await asyncio.wait_for(proc.communicate(), timeout=1.5)
            txt = out_b.decode("utf-8", errors="replace").strip()
            return int(txt.splitlines()[0]) if txt and txt.splitlines()[0].isdigit() else existing_id
        except Exception:
            return existing_id


@dataclass
class BackgroundJob:
    """Tracked background shell job with live ring-buffer logs and progress state."""

    id: str
    title: str
    command: str
    cwd: Path
    sandbox_mode: str = "off"
    status: str = "running"  # "running" | "done" | "failed" | "cancelled"
    started_at: float = field(default_factory=time.monotonic)
    finished_at: float | None = None
    exit_code: int | None = None
    progress_pct: int | None = None
    latest_line: str = ""
    notify_id: int | None = None
    logs: deque[str] = field(default_factory=lambda: deque(maxlen=150))
    task: asyncio.Task[Any] | None = field(default=None, repr=False)
    proc_holder: dict[str, Any] = field(default_factory=dict, repr=False)
    error_note: str | None = None

    @property
    def elapsed_s(self) -> float:
        end = self.finished_at if self.finished_at is not None else time.monotonic()
        return max(0.0, round(end - self.started_at, 1))

    def summary_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "command": self.command,
            "status": self.status,
            "elapsed_s": self.elapsed_s,
            "progress_pct": self.progress_pct,
            "exit_code": self.exit_code,
            "latest_line": self.latest_line,
            "error_note": self.error_note,
        }


class JobManager:
    """Coordinates Baymax background tasks, live KDE popups, and clean exit teardown."""

    def __init__(self, *, notifier: DesktopPopupNotifier | None = None) -> None:
        self.notifier = notifier or DesktopPopupNotifier()
        self._jobs: dict[str, BackgroundJob] = {}
        self._seq = 0

    def start_shell_job(
        self,
        argv: list[str],
        *,
        command: str,
        cwd: Path,
        title: str = "",
        sandbox_mode: str = "off",
        timeout_s: float = 600.0,
        idle_timeout_s: float = 150.0,
        on_complete: Callable[[BackgroundJob], Any] | None = None,
    ) -> BackgroundJob:
        self._seq += 1
        job_id = f"job_{self._seq}"
        clean_title = (title or command).strip()
        if len(clean_title) > 54:
            clean_title = clean_title[:51] + "..."
        job = BackgroundJob(
            id=job_id,
            title=clean_title,
            command=command,
            cwd=cwd,
            sandbox_mode=sandbox_mode,
        )
        self._jobs[job_id] = job
        job.task = asyncio.create_task(
            self._run_job(
                job,
                argv,
                timeout_s=timeout_s,
                idle_timeout_s=idle_timeout_s,
                on_complete=on_complete,
            )
        )
        return job

    async def _run_job(
        self,
        job: BackgroundJob,
        argv: list[str],
        *,
        timeout_s: float,
        idle_timeout_s: float,
        on_complete: Callable[[BackgroundJob], Any] | None,
    ) -> None:
        last_push_t = 0.0

        def _on_line(line: str, _is_err: bool) -> None:
            nonlocal last_push_t
            job.latest_line = line[:200]
            if not job.logs or job.logs[-1] != line:
                job.logs.append(line)
            pct = extract_progress_pct(line)
            prev_pct = job.progress_pct
            if pct is not None:
                job.progress_pct = pct
            now = time.monotonic()
            pct_jump = pct is not None and (prev_pct is None or abs(pct - prev_pct) >= 5)
            if job.task is not None and not job.task.done() and (now - last_push_t >= 1.5 or pct_jump):
                last_push_t = now
                asyncio.create_task(self._push_progress(job))

        try:
            job.notify_id = await self.notifier.notify(
                job.id,
                f"Baymax ♥ · Started {job.id}",
                f"{job.title}",
                progress_pct=0,
                force=True,
            )
            code, _out, _err, timeout_reason = await stream_subprocess(
                argv,
                job.cwd,
                timeout_s=timeout_s,
                idle_timeout_s=idle_timeout_s,
                on_line=_on_line,
                proc_holder=job.proc_holder,
            )
            job.exit_code = code
            job.finished_at = time.monotonic()
            if timeout_reason:
                job.status = "failed"
                job.error_note = timeout_reason
            elif code == 0:
                job.status = "done"
                job.progress_pct = 100
            else:
                job.status = "failed"
                job.error_note = f"exit code {code}"
        except asyncio.CancelledError:
            job.status = "cancelled"
            job.finished_at = job.finished_at or time.monotonic()
            job.error_note = "cancelled"
            raise
        except Exception as exc:
            job.status = "failed"
            job.finished_at = time.monotonic()
            job.error_note = str(exc)
        finally:
            if job.status == "running":
                job.status = "cancelled"
                job.finished_at = job.finished_at or time.monotonic()
            if job.status == "done":
                await self.notifier.notify(
                    job.id,
                    f"Baymax ♥ · Done ({job.id})",
                    f"{job.title} completed in {job.elapsed_s:.1f}s.",
                    existing_id=job.notify_id,
                    progress_pct=100,
                    force=True,
                )
            elif job.status in ("failed", "cancelled"):
                await self.notifier.notify(
                    job.id,
                    f"Baymax ♥ · {job.status.title()} ({job.id})",
                    f"{job.title}: {job.error_note or job.latest_line or 'stopped'}",
                    existing_id=job.notify_id,
                    urgency="critical" if job.status == "failed" else "normal",
                    force=True,
                )
            if on_complete is not None:
                with contextlib.suppress(Exception):
                    on_complete(job)

    async def _push_progress(self, job: BackgroundJob) -> None:
        if job.status != "running":
            return
        pct_str = f"{job.progress_pct}% · " if job.progress_pct is not None else ""
        body = f"{pct_str}{job.elapsed_s:.0f}s\n{job.latest_line}" if job.latest_line else f"{pct_str}{job.elapsed_s:.0f}s"
        job.notify_id = await self.notifier.notify(
            job.id,
            f"Baymax ♥ · {job.title}",
            body,
            existing_id=job.notify_id,
            progress_pct=job.progress_pct,
        )

    def active_count(self) -> int:
        return sum(1 for j in self._jobs.values() if j.status == "running")

    def list_jobs(self) -> list[dict[str, Any]]:
        return [j.summary_dict() for j in self._jobs.values()]

    def tail_job(self, job_id: str, *, lines: int = 25) -> dict[str, Any] | None:
        job = self._jobs.get(job_id)
        if job is None and self._jobs and not job_id:
            job = list(self._jobs.values())[-1]
        if job is None:
            return None
        tail = list(job.logs)[-max(1, min(120, lines)) :]
        return {**job.summary_dict(), "lines": tail}

    async def cancel_job(self, job_id: str) -> bool:
        job = self._jobs.get(job_id)
        if job is None or job.status != "running":
            return False
        job.status = "cancelled"
        job.finished_at = time.monotonic()
        job.error_note = "cancelled"
        proc = job.proc_holder.get("proc")
        if proc is not None:
            await _terminate_process_group(proc)
        if job.task is not None and not job.task.done():
            job.task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await job.task
        return True

    async def shutdown_all(self) -> int:
        """Cancel all running background jobs & kill child process groups before exit."""
        running = [jid for jid, j in self._jobs.items() if j.status == "running"]
        for jid in running:
            await self.cancel_job(jid)
        return len(running)
