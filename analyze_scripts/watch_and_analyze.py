"""
watch_and_analyze.py
--------------------
Watches collection_log.txt for a completion signal, then runs run_ai_analysis.py.

Detection logic (either triggers):
  1. Log line contains "stopping gracefully" or "All creators exhausted"
     → collection was explicitly stopped or finished
  2. collected_metadata.csv has not been modified for STALE_MINUTES minutes
     AND the file has at least MIN_ROWS rows
     → collection likely stopped without a clean exit

Usage (run in a separate terminal while collection runs):
    python watch_and_analyze.py

Or in the background:
    python watch_and_analyze.py &
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

# ── Config ────────────────────────────────────────────────────────────────────
ROOT            = Path(__file__).parent.parent        # botfarm_AIES_ver2/
LOG_FILE        = ROOT / "data" / "raw" / "collection_log.txt"
COLLECTED_CSV   = ROOT / "data" / "raw" / "collected_metadata.csv"
ANALYSIS_SCRIPT = Path(__file__).parent / "run_ai_analysis.py"

POLL_INTERVAL  = 30    # seconds between checks
STALE_MINUTES  = 5     # consider collection done if no writes for this long
MIN_ROWS       = 1000  # don't trigger on stale if file is tiny (still starting up)

COMPLETION_SIGNALS = [
    "stopping gracefully",
    "all creators exhausted",
    "collection complete",
    "total runtime",
]

# ── Helpers ───────────────────────────────────────────────────────────────────

def log(msg: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def count_csv_rows(path: Path) -> int:
    """Fast line count (each line = 1 token row after header)."""
    try:
        with open(path, "rb") as f:
            return sum(1 for _ in f) - 1  # subtract header
    except Exception:
        return 0


def last_modified_seconds_ago(path: Path) -> float:
    try:
        return time.time() - path.stat().st_mtime
    except Exception:
        return float("inf")


def check_log_for_completion(path: Path) -> bool:
    """Return True if the log file contains any completion signal line."""
    if not path.exists():
        return False
    try:
        # Only read last 50 lines for efficiency
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            lines = f.readlines()
        tail = "".join(lines[-50:]).lower()
        return any(sig in tail for sig in COMPLETION_SIGNALS)
    except Exception:
        return False


def check_stale(csv_path: Path) -> bool:
    """Return True if CSV exists, has enough rows, and hasn't been touched for a while."""
    if not csv_path.exists():
        return False
    rows = count_csv_rows(csv_path)
    stale_secs = last_modified_seconds_ago(csv_path)
    return rows >= MIN_ROWS and stale_secs >= STALE_MINUTES * 60


def run_analysis() -> None:
    log(f"Triggering analysis: {ANALYSIS_SCRIPT}")
    result = subprocess.run(
        [sys.executable, str(ANALYSIS_SCRIPT)],
        cwd=str(HERE),
    )
    if result.returncode == 0:
        log("Analysis completed successfully.")
    else:
        log(f"Analysis exited with code {result.returncode}.")


# ── Main loop ─────────────────────────────────────────────────────────────────

def main() -> None:
    log("=" * 55)
    log("Collection watcher started")
    log(f"Watching : {LOG_FILE}")
    log(f"CSV      : {COLLECTED_CSV}")
    log(f"Poll     : every {POLL_INTERVAL}s")
    log(f"Stale    : {STALE_MINUTES} min with ≥{MIN_ROWS:,} rows")
    log("=" * 55)

    triggered = False

    try:
        while not triggered:
            time.sleep(POLL_INTERVAL)

            # Check 1: explicit completion signal in log
            if check_log_for_completion(LOG_FILE):
                rows = count_csv_rows(COLLECTED_CSV)
                log(f"Completion signal detected in log. CSV has {rows:,} rows.")
                triggered = True

            # Check 2: CSV stale (collection stopped without clean exit)
            elif check_stale(COLLECTED_CSV):
                rows = count_csv_rows(COLLECTED_CSV)
                stale = last_modified_seconds_ago(COLLECTED_CSV) / 60
                log(f"CSV stale for {stale:.1f} min with {rows:,} rows — assuming collection ended.")
                triggered = True

            else:
                rows = count_csv_rows(COLLECTED_CSV) if COLLECTED_CSV.exists() else 0
                stale = last_modified_seconds_ago(COLLECTED_CSV) / 60 if COLLECTED_CSV.exists() else 0
                log(f"Still collecting... {rows:,} rows, last write {stale:.1f} min ago")

    except KeyboardInterrupt:
        log("Watcher interrupted.")
        choice = input("Run analysis now anyway? [y/N]: ").strip().lower()
        if choice == "y":
            triggered = True

    if triggered:
        run_analysis()


if __name__ == "__main__":
    main()
