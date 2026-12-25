#!/usr/bin/env python3
"""Collect baymax v_1_35b hidden states via POST /v1/baymax/gate and fit/recalibrate baymax_gate.bin."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from local_ai.baymax_head import DEFAULT_CALIBRATION_ROWS, DEFAULT_HEAD_SPECS
from local_ai.cli import run_gate_recalibration

HEAD_SPECS = DEFAULT_HEAD_SPECS
CALIBRATION_ROWS = list(DEFAULT_CALIBRATION_ROWS)


async def collect_and_fit(
    *,
    from_cache: bool = False,
    from_logs: bool = False,
    logs_path: Path | None = None,
    out_path: Path | None = None,
    dry_run: bool = False,
) -> dict:
    t0 = time.perf_counter()
    summary = await run_gate_recalibration(
        from_cache=from_cache,
        from_logs=from_logs,
        logs_path=logs_path,
        out_path=out_path,
        dry_run=dry_run,
    )
    elapsed = time.perf_counter() - t0
    action = "Dry-run evaluated" if dry_run else f"Wrote {summary['out_path']}"
    print(f"\n[fit-gate] {action} ({summary['total_samples']} samples, dim={summary['hidden_dim']}) in {elapsed:.1f}s")
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Fit or recalibrate baymax_gate.bin")
    p.add_argument("--from-cache", action="store_true", help="Use only .baymax/calib_hidden_cache.json without starting the engine")
    p.add_argument("--from-logs", action="store_true", help="Merge real turn telemetry from gate_logs.jsonl")
    p.add_argument("--logs", type=Path, default=None, help="Explicit gate_logs.jsonl path")
    p.add_argument("--out", type=Path, default=None, help="Output BMHD path")
    p.add_argument("--dry-run", action="store_true", help="Evaluate OOF metrics without modifying baymax_gate.bin")
    ns = p.parse_args()
    asyncio.run(
        collect_and_fit(
            from_cache=ns.from_cache,
            from_logs=ns.from_logs or (ns.logs is not None),
            logs_path=ns.logs,
            out_path=ns.out,
            dry_run=ns.dry_run,
        )
    )
