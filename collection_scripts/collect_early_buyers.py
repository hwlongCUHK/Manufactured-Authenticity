"""
collect_early_buyers.py
-----------------------
Collect the first N buy trades for each token in the 4,000-token HHI sample
using the Pump.fun v3 API (/trades/all/{mint}).

Since the API returns trades newest-first, we paginate backwards to find
the earliest buy trades (those occurring within EARLY_WINDOW_SEC of launch).

Key variables produced:
  token-level (early_buyer_data.csv):
    token_address, cluster, creator_wallet, buyer_wallet,
    trade_rank, sol_amount, timestamp, seconds_after_launch

  token-level stats (early_buyer_stats.csv):
    token_address, cluster, creator_wallet,
    n_early_buyers       -- unique buyer wallets in first EARLY_WINDOW_SEC
    same_creator_reuse   -- frac of early buyers who also bought another
                           token from same creator (within HHI sample)
    top_buyer_is_creator -- earliest buyer wallet == creator wallet

Usage:
  python collect_early_buyers.py [--pumpfun-jwt YOUR_JWT]
                                  [--sample-per-cluster 1000]

If --pumpfun-jwt is not given, reads PUMPFUN_JWT environment variable.
Without a JWT the API may rate-limit more aggressively; the script will
back off and retry.

Estimated run time: ~2-3 hours for 4,000 tokens.
Safe to interrupt and resume.
"""

from __future__ import annotations

import argparse
import csv
import logging
import os
import time
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import requests
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(
            Path(__file__).parent.parent / "data" / "raw" / "early_buyers_log.txt",
            mode="a", encoding="utf-8",
        ),
    ],
)
log = logging.getLogger(__name__)

ROOT         = Path(__file__).parent.parent
RAW_DIR      = ROOT / "data" / "raw"
PROC_DIR     = ROOT / "data" / "processed"
SCORES_CSV   = PROC_DIR / "collected_ai_scores.csv"
CREATOR_CSV  = PROC_DIR / "creator_profiles.csv"
CREATOR_SUM  = ROOT / "data" / "raw" / "pumpfun_data" / "creator_summary.csv"
HHI_CSV      = PROC_DIR / "holder_hhi_by_cluster.csv"
OUT_BUYERS   = PROC_DIR / "early_buyer_data.csv"
OUT_STATS    = PROC_DIR / "early_buyer_stats.csv"
PROGRESS_CSV = RAW_DIR / "early_buyers_progress.csv"
RAW_DIR.mkdir(parents=True, exist_ok=True)

BASE_URL         = "https://frontend-api-v3.pump.fun"
COMMON_HEADERS   = {
    "Accept": "application/json",
    "Origin": "https://pump.fun",
    "Referer": "https://pump.fun/",
    "User-Agent": "Mozilla/5.0",
}
TRADES_LIMIT     = 50
REQUEST_DELAY    = 0.35
BACKOFF_429      = 40
MAX_PAGES_BACK   = 20        # max pages to paginate backwards per token
EARLY_WINDOW_SEC = 600       # first 10 minutes after launch = "early buyers"
CHECKPOINT_EVERY = 100

CLUSTER_ORDER   = ["High-Velocity Bots", "Passive Launchers", "AI-Content Creators", "Organic Creators"]
KMEANS_K        = 4; KMEANS_SEED = 42; KMEANS_N_INIT = 20
KMEANS_FEATURES = ["log_vel", "empty_rate", "frac_ai", "desc_diversity"]

BUYER_FIELDS = [
    "token_address", "cluster", "creator_wallet",
    "trade_rank", "buyer_wallet", "sol_amount", "token_amount",
    "timestamp", "seconds_after_launch", "tx_signature",
]
STATS_FIELDS = [
    "token_address", "cluster", "creator_wallet",
    "n_early_buyers", "n_early_buys", "mean_sol_per_buy",
    "same_creator_reuse", "top_buyer_is_creator",
    "first_buy_seconds_after_launch",
]


def build_cluster_map() -> pd.DataFrame:
    scores = pd.read_csv(SCORES_CSV, usecols=["creator_wallet", "desc_ai_score"],
                         low_memory=False)
    scores["desc_ai_score"] = pd.to_numeric(scores["desc_ai_score"], errors="coerce").fillna(0.0)
    frac_ai = (scores.groupby("creator_wallet")["desc_ai_score"]
               .apply(lambda x: (x > 0).mean()).rename("frac_ai").reset_index())
    creator = pd.read_csv(CREATOR_CSV, usecols=["creator_wallet","empty_rate","desc_diversity"],
                          low_memory=False)
    creator.columns = [c.strip() for c in creator.columns]
    creator["empty_rate"]     = pd.to_numeric(creator["empty_rate"],     errors="coerce").fillna(0.0).clip(0,1)
    creator["desc_diversity"] = pd.to_numeric(creator["desc_diversity"], errors="coerce").fillna(0.0).clip(0,1)
    creator = creator.merge(frac_ai, on="creator_wallet", how="left")
    creator["frac_ai"] = creator["frac_ai"].fillna(0.0)
    if CREATOR_SUM.exists():
        csum = pd.read_csv(CREATOR_SUM, usecols=["creator_wallet","tokens_created","active_days"],
                           low_memory=False)
        csum["active_days"] = pd.to_numeric(csum["active_days"], errors="coerce").fillna(1).clip(lower=1)
        csum["vel_dune"]    = pd.to_numeric(csum["tokens_created"], errors="coerce").fillna(0) / csum["active_days"]
        creator = creator.merge(csum[["creator_wallet","vel_dune"]], on="creator_wallet", how="left")
    else:
        creator["vel_dune"] = 1.0
    creator["vel_dune"] = creator["vel_dune"].fillna(1.0).clip(lower=0)
    creator["log_vel"]  = np.log1p(creator["vel_dune"])
    for f in KMEANS_FEATURES:
        creator[f] = creator.get(f, pd.Series(0.0, index=creator.index)).fillna(0.0)
    X  = creator[KMEANS_FEATURES].values
    Xs = StandardScaler().fit_transform(X)
    km = KMeans(n_clusters=KMEANS_K, random_state=KMEANS_SEED, n_init=KMEANS_N_INIT)
    creator["_raw"] = km.fit_predict(Xs)
    cs = creator.groupby("_raw").agg(
        med_vel=("vel_dune","median"), med_frac_ai=("frac_ai","median"),
        med_empty=("empty_rate","median"))
    remaining = list(cs.index); name_map: dict = {}
    hv  = cs.loc[remaining,"med_vel"].idxmax();    name_map[hv]="High-Velocity Bots"; remaining.remove(hv)
    ai  = cs.loc[remaining,"med_frac_ai"].idxmax(); name_map[ai]="AI-Content Creators"; remaining.remove(ai)
    org = cs.loc[remaining,"med_empty"].idxmin();  name_map[org]="Organic Creators"; remaining.remove(org)
    name_map[remaining[0]] = "Passive Launchers"
    creator["cluster"] = creator["_raw"].map(name_map)
    return creator[["creator_wallet","cluster"]].drop_duplicates("creator_wallet")


def api_get(session: requests.Session, path: str, params: dict) -> Optional[list]:
    url = BASE_URL + path
    for attempt in range(4):
        try:
            r = session.get(url, params=params, timeout=20)
            if r.status_code == 429:
                log.warning("Rate limited — sleeping %ds", BACKOFF_429)
                time.sleep(BACKOFF_429)
                continue
            if r.status_code != 200:
                log.debug("API %s → %d", path, r.status_code)
                return None
            return r.json()
        except Exception as exc:
            log.debug("API %s attempt %d: %s", path, attempt, exc)
            time.sleep(3 * (attempt + 1))
    return None


def fetch_early_buys(session, token_address: str, launch_ts_s: float) -> list:
    """
    Return list of buy trades within EARLY_WINDOW_SEC of launch_ts_s.
    Paginates backwards (newest first) until we pass the launch window.
    """
    cutoff = launch_ts_s + EARLY_WINDOW_SEC
    all_early = []

    for page in range(MAX_PAGES_BACK):
        offset = page * TRADES_LIMIT
        trades = api_get(
            session,
            f"/trades/all/{token_address}",
            {"limit": TRADES_LIMIT, "offset": offset, "minimumSize": 0},
        )
        time.sleep(REQUEST_DELAY)

        if not trades:
            break

        for t in trades:
            ts = t.get("timestamp", 0)
            if ts and ts <= cutoff:
                if t.get("is_buy", False):
                    all_early.append(t)

        # trades are newest-first; if oldest on this page is before launch, we're done
        oldest_ts = min((t.get("timestamp", 0) for t in trades), default=0)
        if oldest_ts > 0 and oldest_ts < launch_ts_s:
            break

    return all_early


def load_progress() -> set:
    if not PROGRESS_CSV.exists():
        return set()
    try:
        return set(pd.read_csv(PROGRESS_CSV)["token_address"].tolist())
    except Exception:
        return set()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pumpfun-jwt", default=os.environ.get("PUMPFUN_JWT", ""))
    args = parser.parse_args()

    log.info("=" * 60)
    log.info("Early Buyer Collection (Pump.fun API)")
    log.info("=" * 60)

    # ── Load HHI sample tokens ────────────────────────────────────────────────
    log.info("Loading HHI sample tokens ...")
    # holder_hhi_by_cluster.csv has summary stats but not token addresses.
    # Use the raw top_holders_sample.csv to get the actual token addresses.
    holders_raw = pd.read_csv(
        RAW_DIR / "top_holders_sample.csv", header=None,
        names=["token_address","quadrant","creator_wallet","empty_rate","frac_ai",
               "holder_count","is_complete","rank","holder_wallet","raw_amount",
               "pct_supply","collected_at"],
        low_memory=False,
    )
    tokens = holders_raw[["token_address","creator_wallet"]].drop_duplicates("token_address")
    log.info("  %d unique tokens in HHI sample", len(tokens))

    # ── Join first launch timestamps ──────────────────────────────────────────
    scores = pd.read_csv(SCORES_CSV, usecols=["token_address","creator_wallet","created_timestamp"],
                         low_memory=False)
    scores["created_timestamp"] = pd.to_numeric(scores["created_timestamp"], errors="coerce")
    token_ts = scores[["token_address","created_timestamp"]].dropna()
    tokens = tokens.merge(token_ts, on="token_address", how="left")
    tokens["launch_ts_s"] = tokens["created_timestamp"] / 1000  # ms → s
    tokens = tokens.dropna(subset=["launch_ts_s"])

    # ── Join cluster ──────────────────────────────────────────────────────────
    log.info("Building cluster assignments ...")
    cluster_map = build_cluster_map()
    tokens = tokens.merge(cluster_map, on="creator_wallet", how="left")
    tokens = tokens.dropna(subset=["cluster"])
    for cl in CLUSTER_ORDER:
        log.info("  %s: %d tokens", cl, (tokens["cluster"] == cl).sum())

    # ── Resume ────────────────────────────────────────────────────────────────
    done = load_progress()
    remaining = tokens[~tokens["token_address"].isin(done)]
    log.info("  %d done, %d remaining", len(done), len(remaining))

    # ── Set up session ────────────────────────────────────────────────────────
    session = requests.Session()
    session.headers.update(COMMON_HEADERS)
    if args.pumpfun_jwt:
        session.headers["Authorization"] = f"Bearer {args.pumpfun_jwt}"
        log.info("Using JWT authentication")
    else:
        log.warning("No JWT — API may rate-limit more aggressively")

    buyer_mode = "a" if OUT_BUYERS.exists() else "w"
    prog_mode  = "a" if PROGRESS_CSV.exists() else "w"

    n_processed = 0
    total = len(remaining)

    with (
        open(OUT_BUYERS, buyer_mode, newline="", encoding="utf-8") as bf,
        open(PROGRESS_CSV, prog_mode, newline="", encoding="utf-8") as pf,
    ):
        buyer_writer = csv.DictWriter(bf, fieldnames=BUYER_FIELDS)
        if buyer_mode == "w":
            buyer_writer.writeheader()
        prog_writer = csv.writer(pf)
        if prog_mode == "w":
            prog_writer.writerow(["token_address"])

        for _, row in remaining.iterrows():
            token   = row["token_address"]
            creator = row["creator_wallet"]
            cluster = row["cluster"]
            launch  = row["launch_ts_s"]

            log.info("[%d/%d] %s (%s)", n_processed + 1, total, token[:12], cluster)
            early_buys = fetch_early_buys(session, token, launch)

            for rank, t in enumerate(early_buys, 1):
                ts = t.get("timestamp", 0)
                buyer_writer.writerow({
                    "token_address":         token,
                    "cluster":               cluster,
                    "creator_wallet":        creator,
                    "trade_rank":            rank,
                    "buyer_wallet":          t.get("user", ""),
                    "sol_amount":            t.get("sol_amount", ""),
                    "token_amount":          t.get("token_amount", ""),
                    "timestamp":             ts,
                    "seconds_after_launch":  round(ts - launch, 1) if ts else "",
                    "tx_signature":          t.get("signature", ""),
                })

            prog_writer.writerow([token])
            n_processed += 1
            log.info("  → %d early buys found", len(early_buys))

            if n_processed % CHECKPOINT_EVERY == 0:
                bf.flush(); pf.flush()
                log.info("  [checkpoint] %d/%d", n_processed, total)

        bf.flush(); pf.flush()

    log.info("Collection complete: %d tokens", n_processed)

    # ── Post-process: compute stats ───────────────────────────────────────────
    if OUT_BUYERS.exists() and OUT_BUYERS.stat().st_size > 200:
        log.info("Computing early buyer stats ...")
        buyers = pd.read_csv(OUT_BUYERS)

        # Per-creator buyer sets (for same-creator reuse)
        creator_buyers = buyers.groupby("creator_wallet")["buyer_wallet"].apply(set).to_dict()

        stats_rows = []
        for token, grp in buyers.groupby("token_address"):
            creator = grp["creator_wallet"].iloc[0]
            cluster = grp["cluster"].iloc[0]
            my_buyers = set(grp["buyer_wallet"])
            creator_all_buyers = creator_buyers.get(creator, set())
            other_buyers = creator_all_buyers - my_buyers

            reuse = len(my_buyers & other_buyers) / len(my_buyers) if my_buyers else np.nan
            grp_sorted = grp.sort_values("trade_rank")
            top_buyer  = grp_sorted.iloc[0]["buyer_wallet"] if len(grp_sorted) else ""

            stats_rows.append({
                "token_address":              token,
                "cluster":                    cluster,
                "creator_wallet":             creator,
                "n_early_buyers":             len(my_buyers),
                "n_early_buys":               len(grp),
                "mean_sol_per_buy":           round(grp["sol_amount"].mean(), 6) if "sol_amount" in grp else np.nan,
                "same_creator_reuse":         round(reuse, 4) if not np.isnan(reuse) else np.nan,
                "top_buyer_is_creator":       (top_buyer == creator),
                "first_buy_seconds_after_launch": grp_sorted.iloc[0]["seconds_after_launch"] if len(grp_sorted) else np.nan,
            })

        stats_df = pd.DataFrame(stats_rows)
        stats_df.to_csv(OUT_STATS, index=False)
        log.info("Saved stats: %s", OUT_STATS)

        # Summary by cluster
        for cl in CLUSTER_ORDER:
            sub = stats_df[stats_df["cluster"] == cl]
            if len(sub) == 0:
                continue
            log.info(
                "%s: n=%d  mean_early_buyers=%.1f  mean_reuse=%.3f  top_buyer_is_creator=%.2f",
                cl, len(sub),
                sub["n_early_buyers"].mean(),
                sub["same_creator_reuse"].mean(),
                sub["top_buyer_is_creator"].mean(),
            )


if __name__ == "__main__":
    main()
