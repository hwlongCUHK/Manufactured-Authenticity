"""
compute_timing_features.py
--------------------------
Compute per-creator launch timing variables from existing token timestamps.
No new API calls required — uses collected_ai_scores.csv.

Variables produced (creator-level):
  n_launches                 -- total tokens in dataset
  median_interlaunch_sec     -- median gap between consecutive launches (seconds)
  mean_interlaunch_sec       -- mean gap
  interlaunch_cv             -- coefficient of variation (std/mean) of gaps; low = regular/scripted
  burstiness                 -- (std - mean) / (std + mean); negative = more regular than Poisson
  launch_hour_entropy        -- Shannon entropy of launch hour-of-day distribution (bits)
                                high = launches spread across all hours (bot-like)
                                low  = concentrated in human working hours
  launch_weekend_frac        -- fraction of launches on Sat/Sun
  daily_peak_launches        -- max launches in any single UTC day
  active_span_days           -- days between first and last launch

Outputs -> data/processed/
  creator_timing_features.csv
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import entropy as scipy_entropy

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

ROOT      = Path(__file__).parent.parent
PROC_DIR  = ROOT / "data" / "processed"
SCORES_CSV = PROC_DIR / "collected_ai_scores.csv"
OUT_CSV    = PROC_DIR / "creator_timing_features.csv"
PROC_DIR.mkdir(parents=True, exist_ok=True)


def compute_timing(group: pd.DataFrame) -> pd.Series:
    ts = group["ts"].sort_values().values          # numpy datetime64
    ts_s = ts.astype("int64") / 1e9               # seconds since epoch

    n = len(ts_s)
    diffs = np.diff(ts_s)                          # inter-launch intervals in seconds

    if len(diffs) == 0:
        return pd.Series({
            "n_launches": n, "median_interlaunch_sec": np.nan,
            "mean_interlaunch_sec": np.nan, "interlaunch_cv": np.nan,
            "burstiness": np.nan, "launch_hour_entropy": np.nan,
            "launch_weekend_frac": np.nan, "daily_peak_launches": 1,
            "active_span_days": 0.0,
        })

    mu   = diffs.mean()
    sig  = diffs.std(ddof=1) if len(diffs) > 1 else 0.0
    cv   = sig / mu if mu > 0 else np.nan
    burst = (sig - mu) / (sig + mu) if (sig + mu) > 0 else np.nan

    hours = group["hour"].values
    counts = np.bincount(hours, minlength=24).astype(float)
    probs  = counts / counts.sum()
    hour_ent = float(scipy_entropy(probs + 1e-12, base=2))

    weekend_frac = group["is_weekend"].mean()
    daily_peak   = group["date"].value_counts().max()
    span_days    = (ts_s[-1] - ts_s[0]) / 86400.0

    return pd.Series({
        "n_launches":           n,
        "median_interlaunch_sec": float(np.median(diffs)),
        "mean_interlaunch_sec":   float(mu),
        "interlaunch_cv":         float(cv) if not np.isnan(cv) else np.nan,
        "burstiness":             float(burst) if not np.isnan(burst) else np.nan,
        "launch_hour_entropy":    hour_ent,
        "launch_weekend_frac":    float(weekend_frac),
        "daily_peak_launches":    int(daily_peak),
        "active_span_days":       float(span_days),
    })


def main() -> None:
    log.info("Loading %s ...", SCORES_CSV)
    df = pd.read_csv(
        SCORES_CSV,
        usecols=["creator_wallet", "created_timestamp"],
        low_memory=False,
    )
    df["created_timestamp"] = pd.to_numeric(df["created_timestamp"], errors="coerce")
    df = df.dropna(subset=["created_timestamp"])
    df["ts"]         = pd.to_datetime(df["created_timestamp"], unit="ms", utc=True)
    df["hour"]       = df["ts"].dt.hour
    df["is_weekend"] = df["ts"].dt.dayofweek >= 5
    df["date"]       = df["ts"].dt.date
    log.info("  %d token rows loaded", len(df))

    log.info("Computing timing features per creator ...")
    result = (
        df.groupby("creator_wallet")[["ts","hour","is_weekend","date"]]
        .apply(compute_timing)
        .reset_index()
    )
    log.info("  %d creator rows computed", len(result))

    result.to_csv(OUT_CSV, index=False)
    log.info("Saved: %s", OUT_CSV)

    # Print summary by percentile
    for col in ["median_interlaunch_sec", "interlaunch_cv", "burstiness", "launch_hour_entropy"]:
        vals = result[col].dropna()
        log.info(
            "  %s: p10=%.2f  p50=%.2f  p90=%.2f",
            col, vals.quantile(0.1), vals.quantile(0.5), vals.quantile(0.9),
        )


if __name__ == "__main__":
    main()
