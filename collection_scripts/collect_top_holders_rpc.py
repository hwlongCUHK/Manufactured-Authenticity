"""
collect_top_holders_rpc.py
--------------------------
Collect top holder distribution for a stratified sample of tokens
using Solana mainnet RPC — no pump.fun JWT required.

Sampling is stratified by continuous 2D manufacturing quadrant
(automation_level × genai_score), matching analyze_continuous.py.

Usage:
    python collect_top_holders_rpc.py [--sample-per-quadrant 1000] [--rpc-url URL]

Output:
    ../data/top_holders_sample.csv    — raw holder rows (top 20 per token)
    ../data/holder_hhi_by_class.csv   — per-token HHI + quadrant label
    ../data/holders_rpc_progress.csv  — checkpoint (safe to interrupt & resume)
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
import requests

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT         = Path(__file__).parent.parent          # botfarm_AIES_ver2/
RAW_DIR      = ROOT / "data" / "raw"
PROC_DIR     = ROOT / "data" / "processed"
SCORES_CSV   = PROC_DIR / "collected_ai_scores.csv"
CREATOR_CSV  = PROC_DIR / "creator_profiles.csv"
OUT_CSV      = RAW_DIR / "top_holders_sample.csv"
HHI_CSV      = PROC_DIR / "holder_hhi_by_class.csv"
PROGRESS_CSV = RAW_DIR / "holders_rpc_progress.csv"
LOG_FILE     = RAW_DIR / "holders_rpc_log.txt"

# ── Continuous 2D thresholds (must match analyze_continuous.py) ────────────────
AUTOMATION_THRESH = 0.50
GENAI_THRESH      = 0.20

QUADRANT_LABELS = {
    ("hi", "hi"): "Sophisticated Bots",
    ("hi", "lo"): "Mass-Production Bots",
    ("lo", "hi"): "AI-Assisted Creators",
    ("lo", "lo"): "Organic Creators",
}
QUADRANT_ORDER = [
    "Mass-Production Bots",
    "Sophisticated Bots",
    "AI-Assisted Creators",
    "Organic Creators",
]

# ── Solana RPC ─────────────────────────────────────────────────────────────────
DEFAULT_RPC   = "https://api.mainnet-beta.solana.com"
REQUEST_DELAY = 0.5
BACKOFF_429   = 30
CHECKPOINT_EVERY = 200

HOLDER_FIELDS = [
    "token_address", "quadrant", "creator_wallet",
    "automation_level", "genai_score",
    "tokens_created_by_creator", "is_complete",
    "holder_rank", "holder_wallet", "holder_balance_ui",
    "holder_pct_of_supply", "collected_at",
]
HHI_FIELDS = [
    "token_address", "quadrant", "creator_wallet",
    "automation_level", "genai_score", "is_complete",
    "n_holders_returned", "top1_pct", "top5_pct", "top10_pct", "hhi",
]

RAW_DIR.mkdir(parents=True, exist_ok=True)
PROC_DIR.mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(LOG_FILE, mode="a", encoding="utf-8"),
    ],
)
log = logging.getLogger(__name__)


# ── Quadrant assignment ────────────────────────────────────────────────────────

def load_and_assign_quadrants() -> pd.DataFrame:
    """Load token scores + creator automation level; assign 2D quadrant."""
    log.info(f"Loading scores from {SCORES_CSV}")
    scores = pd.read_csv(SCORES_CSV, low_memory=False,
                         usecols=lambda c: c.strip() in [
                             "token_address", "desc_ai_score", "creator_wallet",
                             "tokens_created_by_creator", "is_complete", "reply_count",
                         ])
    scores.columns = [c.strip() for c in scores.columns]

    log.info(f"Loading creator profiles from {CREATOR_CSV}")
    creator = pd.read_csv(CREATOR_CSV, low_memory=False,
                          usecols=lambda c: c.strip() in ["creator_wallet", "empty_rate"])
    creator.columns = [c.strip() for c in creator.columns]
    creator.rename(columns={"empty_rate": "automation_level"}, inplace=True)

    df = scores.merge(creator, on="creator_wallet", how="left")

    df["automation_level"] = pd.to_numeric(df["automation_level"], errors="coerce").fillna(0.0).clip(0, 1)
    df["desc_ai_score"]    = pd.to_numeric(df["desc_ai_score"],    errors="coerce").fillna(0.0).clip(0, 1)
    df["reply_count"]      = pd.to_numeric(df.get("reply_count",   pd.Series(0, index=df.index)), errors="coerce").fillna(0)
    df["is_complete"]      = df.get("is_complete", pd.Series(False, index=df.index)).fillna(False)

    auto_hi  = df["automation_level"] >= AUTOMATION_THRESH
    genai_hi = df["desc_ai_score"]    >= GENAI_THRESH
    df["quadrant"] = [
        QUADRANT_LABELS[("hi" if a else "lo", "hi" if g else "lo")]
        for a, g in zip(auto_hi, genai_hi)
    ]

    log.info(f"  {len(df):,} tokens assigned to quadrants:")
    for q in QUADRANT_ORDER:
        n = (df["quadrant"] == q).sum()
        log.info(f"    {q:<25} {n:>8,}  ({n/len(df)*100:.1f}%)")
    return df


def build_sample(df: pd.DataFrame, sample_per_quadrant: int) -> pd.DataFrame:
    """Stratified sample: up to sample_per_quadrant tokens per quadrant."""
    frames = []
    for q in QUADRANT_ORDER:
        pool = df[df["quadrant"] == q].copy()
        if len(pool) == 0:
            log.warning(f"  Quadrant '{q}': 0 tokens — skipping")
            continue
        # Prioritize tokens with replies, then graduated
        pool["_priority"] = (pool["reply_count"] > 0).astype(int) * 2 + \
                             pool["is_complete"].astype(int)
        pool = pool.sort_values("_priority", ascending=False)
        n = min(sample_per_quadrant, len(pool))
        frames.append(pool.head(n))
        log.info(f"  Quadrant '{q}': selected {n:,} tokens")

    if not frames:
        raise RuntimeError("No tokens found for any quadrant.")
    return pd.concat(frames, ignore_index=True)


# ── Solana RPC calls ───────────────────────────────────────────────────────────

def rpc_post(session: requests.Session, rpc_url: str, method: str, params: list) -> Optional[dict]:
    payload = {"jsonrpc": "2.0", "id": 1, "method": method, "params": params}
    try:
        r = session.post(rpc_url, json=payload, timeout=15)
        if r.status_code == 429:
            log.warning(f"RPC rate-limited — sleeping {BACKOFF_429}s")
            time.sleep(BACKOFF_429)
            return None
        if r.status_code != 200:
            log.debug(f"RPC {method} status {r.status_code}")
            return None
        data = r.json()
        if "error" in data:
            log.debug(f"RPC {method} error: {data['error']}")
            return None
        return data.get("result")
    except Exception as e:
        log.debug(f"RPC {method} exception: {e}")
        return None


def fetch_top_holders(
    session: requests.Session, rpc_url: str, mint: str
) -> Tuple[List[Dict], float]:
    """Returns (holder_list, total_supply_ui). Uses getTokenLargestAccounts."""
    result = rpc_post(session, rpc_url, "getTokenLargestAccounts", [mint])
    if result is None:
        return [], 0.0
    holders_raw = result.get("value", [])

    supply_result = rpc_post(session, rpc_url, "getTokenSupply", [mint])
    if supply_result is None:
        return [], 0.0
    total_ui = float(supply_result.get("value", {}).get("uiAmount") or 0)

    if total_ui == 0:
        return [], 0.0

    holders = []
    for h in holders_raw:
        ui  = float(h.get("uiAmount") or 0)
        pct = round(ui / total_ui * 100, 6)
        holders.append({"address": h.get("address", ""), "uiAmount": ui, "pct": pct})
    return holders, total_ui


def compute_hhi(pcts: List[float]) -> float:
    total = sum(pcts)
    if total == 0:
        return 0.0
    norm = [p / total for p in pcts]
    return round(sum(s ** 2 for s in norm) * 10_000, 2)


def summarize_holders(holders: List[Dict]) -> Dict:
    if not holders:
        return {"n_holders_returned": 0, "top1_pct": 0, "top5_pct": 0, "top10_pct": 0, "hhi": 0}
    pcts = sorted([h["pct"] for h in holders], reverse=True)
    return {
        "n_holders_returned": len(pcts),
        "top1_pct":           round(pcts[0], 4),
        "top5_pct":           round(sum(pcts[:5]), 4),
        "top10_pct":          round(sum(pcts[:10]), 4),
        "hhi":                compute_hhi(pcts),
    }


def load_progress() -> set:
    if not PROGRESS_CSV.exists():
        return set()
    try:
        return set(pd.read_csv(PROGRESS_CSV)["token_address"].tolist())
    except (pd.errors.EmptyDataError, KeyError):
        return set()


# ── Main ───────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Collect holder HHI via Solana RPC (quadrant-stratified)")
    parser.add_argument("--sample-per-quadrant", type=int, default=1000,
                        help="Tokens to sample per quadrant (default: 1000)")
    parser.add_argument("--rpc-url", default=DEFAULT_RPC,
                        help=f"Solana RPC URL (default: {DEFAULT_RPC})")
    args = parser.parse_args()

    log.info(f"RPC endpoint: {args.rpc_url}")
    session = requests.Session()
    session.headers.update({"Content-Type": "application/json"})

    test = rpc_post(session, args.rpc_url, "getHealth", [])
    log.info(f"RPC health: {test if test else 'no response — proceeding anyway'}")

    df = load_and_assign_quadrants()
    sample_df = build_sample(df, args.sample_per_quadrant)

    done = load_progress()
    remaining = sample_df[~sample_df["token_address"].isin(done)]
    log.info(f"Already done: {len(done):,}  |  Remaining: {len(remaining):,}")

    holder_exists = OUT_CSV.exists()
    hhi_exists    = HHI_CSV.exists()
    prog_exists   = PROGRESS_CSV.exists()

    holder_f   = open(OUT_CSV,      "a", newline="", encoding="utf-8")
    hhi_f      = open(HHI_CSV,      "a", newline="", encoding="utf-8")
    progress_f = open(PROGRESS_CSV, "a", newline="", encoding="utf-8")

    holder_w = csv.DictWriter(holder_f,   fieldnames=HOLDER_FIELDS)
    hhi_w    = csv.DictWriter(hhi_f,      fieldnames=HHI_FIELDS)
    prog_w   = csv.DictWriter(progress_f, fieldnames=["token_address", "status", "ts"])

    if not holder_exists: holder_w.writeheader()
    if not hhi_exists:    hhi_w.writeheader()
    if not prog_exists:   prog_w.writeheader()

    n_done = 0
    n_total = len(remaining)
    try:
        for i, (_, row) in enumerate(remaining.iterrows(), 1):
            mint      = str(row["token_address"])
            quadrant  = str(row["quadrant"])
            creator   = str(row.get("creator_wallet", ""))
            auto_lvl  = float(row.get("automation_level", 0))
            genai_sc  = float(row.get("desc_ai_score", 0))
            vel       = int(row.get("tokens_created_by_creator", 0))
            is_done   = bool(row.get("is_complete", False))
            now       = datetime.utcnow().isoformat()

            holders, _ = fetch_top_holders(session, args.rpc_url, mint)

            for rank, h in enumerate(holders, 1):
                holder_w.writerow({
                    "token_address":            mint,
                    "quadrant":                 quadrant,
                    "creator_wallet":           creator,
                    "automation_level":         round(auto_lvl, 4),
                    "genai_score":              round(genai_sc, 4),
                    "tokens_created_by_creator": vel,
                    "is_complete":              is_done,
                    "holder_rank":              rank,
                    "holder_wallet":            h["address"],
                    "holder_balance_ui":        h["uiAmount"],
                    "holder_pct_of_supply":     h["pct"],
                    "collected_at":             now,
                })

            stats = summarize_holders(holders)
            hhi_w.writerow({
                "token_address":            mint,
                "quadrant":                 quadrant,
                "creator_wallet":           creator,
                "automation_level":         round(auto_lvl, 4),
                "genai_score":              round(genai_sc, 4),
                "is_complete":              is_done,
                **stats,
            })

            prog_w.writerow({"token_address": mint, "status": "ok", "ts": now})
            n_done += 1

            if i % CHECKPOINT_EVERY == 0:
                holder_f.flush(); hhi_f.flush(); progress_f.flush()
                log.info(f"  {i:,}/{n_total:,} | last HHI={stats['hhi']:.1f} n_holders={stats['n_holders_returned']}")

            time.sleep(REQUEST_DELAY)

    except KeyboardInterrupt:
        log.info("Interrupted.")
    finally:
        holder_f.close(); hhi_f.close(); progress_f.close()
        log.info(f"Done. {n_done:,} tokens collected.")

if __name__ == "__main__":
    main()
