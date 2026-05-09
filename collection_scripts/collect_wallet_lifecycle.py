"""
collect_wallet_lifecycle.py
---------------------------
Collect basic lifecycle statistics for all 50,895 creator wallets via
Solana mainnet RPC (getSignaturesForAddress).

One RPC call per wallet fetches up to 100 recent transaction signatures.
From these we derive:

  wallet_age_days         -- span between oldest and newest sig in sample (days)
  tx_count_in_sample      -- number of sigs returned (max 100; saturates for busy wallets)
  had_prior_activity      -- True if any sig pre-dates the wallet's first token launch
  days_wallet_to_launch   -- (first_launch_ts - oldest_known_sig_ts) / 86400
  is_likely_fresh         -- True if wallet_age_days < 14 (created for Pump.fun)

Low days_wallet_to_launch and is_likely_fresh = disposable/purpose-built wallet.
Comparing across clusters tests the "disposable creator" disclosure proposal.

Usage:
  python collect_wallet_lifecycle.py [--rpc-url URL]

Estimated run time: ~4-5 hours for 50,895 wallets at 0.3s/call.
Safe to interrupt and resume.

Outputs -> data/processed/
  creator_wallet_lifecycle.csv
"""

from __future__ import annotations

import argparse
import csv
import logging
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
            Path(__file__).parent.parent / "data" / "raw" / "wallet_lifecycle_log.txt",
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
OUT_CSV      = PROC_DIR / "creator_wallet_lifecycle.csv"
PROGRESS_CSV = RAW_DIR / "wallet_lifecycle_progress.csv"
RAW_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_RPC      = "https://api.mainnet-beta.solana.com"
REQUEST_DELAY    = 0.30
BACKOFF_429      = 40
CHECKPOINT_EVERY = 500
SIG_LIMIT        = 100

CLUSTER_ORDER   = ["High-Velocity Bots", "Passive Launchers", "AI-Content Creators", "Organic Creators"]
KMEANS_K        = 4; KMEANS_SEED = 42; KMEANS_N_INIT = 20
KMEANS_FEATURES = ["log_vel", "empty_rate", "frac_ai", "desc_diversity"]

OUT_FIELDS = [
    "creator_wallet", "cluster",
    "first_launch_ts",
    "tx_count_in_sample",
    "oldest_sig_blocktime", "newest_sig_blocktime",
    "wallet_age_days",
    "had_prior_activity",
    "days_wallet_to_launch",
    "is_likely_fresh",
]


def build_cluster_map() -> pd.DataFrame:
    scores = pd.read_csv(SCORES_CSV, usecols=["creator_wallet","desc_ai_score"],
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


def rpc_post(session: requests.Session, rpc_url: str, method: str,
             params: list) -> Optional[list]:
    payload = {"jsonrpc": "2.0", "id": 1, "method": method, "params": params}
    for attempt in range(3):
        try:
            r = session.post(rpc_url, json=payload, timeout=20)
            if r.status_code == 429:
                log.warning("Rate limited — sleeping %ds", BACKOFF_429)
                time.sleep(BACKOFF_429)
                continue
            if r.status_code != 200:
                return None
            data = r.json()
            return data.get("result")
        except Exception as exc:
            log.debug("RPC attempt %d: %s", attempt, exc)
            time.sleep(3 * (attempt + 1))
    return None


def fetch_lifecycle(session, rpc_url, wallet) -> dict:
    result = rpc_post(session, rpc_url, "getSignaturesForAddress",
                      [wallet, {"limit": SIG_LIMIT, "commitment": "finalized"}])
    time.sleep(REQUEST_DELAY)
    if not result:
        return {"tx_count_in_sample": 0, "oldest_sig_blocktime": None,
                "newest_sig_blocktime": None}
    block_times = [r["blockTime"] for r in result if r.get("blockTime")]
    if not block_times:
        return {"tx_count_in_sample": len(result), "oldest_sig_blocktime": None,
                "newest_sig_blocktime": None}
    return {
        "tx_count_in_sample":   len(result),
        "oldest_sig_blocktime": min(block_times),
        "newest_sig_blocktime": max(block_times),
    }


def load_progress() -> set:
    if not PROGRESS_CSV.exists():
        return set()
    try:
        return set(pd.read_csv(PROGRESS_CSV)["creator_wallet"].tolist())
    except Exception:
        return set()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rpc-url", default=DEFAULT_RPC)
    args = parser.parse_args()

    log.info("=" * 60)
    log.info("Creator Wallet Lifecycle Collection")
    log.info("=" * 60)

    # ── Load creator wallets + first launch timestamps ────────────────────────
    scores = pd.read_csv(SCORES_CSV, usecols=["creator_wallet","created_timestamp"],
                         low_memory=False)
    scores["created_timestamp"] = pd.to_numeric(scores["created_timestamp"], errors="coerce")
    first_launch = (
        scores.dropna(subset=["created_timestamp"])
        .groupby("creator_wallet")["created_timestamp"]
        .min().reset_index()
        .rename(columns={"created_timestamp": "first_launch_ms"})
    )
    first_launch["first_launch_ts"] = first_launch["first_launch_ms"] / 1000

    log.info("Building cluster assignments ...")
    cluster_map = build_cluster_map()
    wallets = first_launch.merge(cluster_map, on="creator_wallet", how="left")
    wallets = wallets.dropna(subset=["cluster"])
    log.info("  %d creator wallets", len(wallets))
    for cl in CLUSTER_ORDER:
        log.info("  %s: %d", cl, (wallets["cluster"] == cl).sum())

    done = load_progress()
    remaining = wallets[~wallets["creator_wallet"].isin(done)]
    log.info("  %d done, %d remaining", len(done), len(remaining))

    session = requests.Session()
    session.headers.update({"Content-Type": "application/json"})

    out_mode  = "a" if OUT_CSV.exists() else "w"
    prog_mode = "a" if PROGRESS_CSV.exists() else "w"
    n_processed = 0
    total = len(remaining)

    with (
        open(OUT_CSV, out_mode, newline="", encoding="utf-8") as of,
        open(PROGRESS_CSV, prog_mode, newline="", encoding="utf-8") as pf,
    ):
        out_writer  = csv.DictWriter(of, fieldnames=OUT_FIELDS)
        prog_writer = csv.writer(pf)
        if out_mode == "w":
            out_writer.writeheader()
        if prog_mode == "w":
            prog_writer.writerow(["creator_wallet"])

        for _, row in remaining.iterrows():
            wallet     = row["creator_wallet"]
            cluster    = row["cluster"]
            launch_ts  = row["first_launch_ts"]

            lc = fetch_lifecycle(session, args.rpc_url, wallet)

            oldest = lc["oldest_sig_blocktime"]
            newest = lc["newest_sig_blocktime"]

            wallet_age   = (newest - oldest) / 86400 if (oldest and newest) else None
            had_prior    = (oldest < launch_ts) if oldest else False
            days_to_lnch = (launch_ts - oldest) / 86400 if (oldest and oldest < launch_ts) else None
            is_fresh     = (wallet_age is not None and wallet_age < 14)

            out_writer.writerow({
                "creator_wallet":       wallet,
                "cluster":              cluster,
                "first_launch_ts":      launch_ts,
                "tx_count_in_sample":   lc["tx_count_in_sample"],
                "oldest_sig_blocktime": oldest,
                "newest_sig_blocktime": newest,
                "wallet_age_days":      round(wallet_age, 2) if wallet_age is not None else "",
                "had_prior_activity":   had_prior,
                "days_wallet_to_launch": round(days_to_lnch, 2) if days_to_lnch is not None else "",
                "is_likely_fresh":      is_fresh,
            })
            prog_writer.writerow([wallet])
            n_processed += 1

            if n_processed % 1000 == 0:
                log.info("  [%d/%d] %s  age=%.1f days  had_prior=%s",
                         n_processed, total, wallet[:12],
                         wallet_age or -1, had_prior)

            if n_processed % CHECKPOINT_EVERY == 0:
                of.flush(); pf.flush()

        of.flush(); pf.flush()

    log.info("Done: %d wallets processed → %s", n_processed, OUT_CSV)

    # ── Quick summary by cluster ──────────────────────────────────────────────
    df = pd.read_csv(OUT_CSV)
    for cl in CLUSTER_ORDER:
        sub = df[df["cluster"] == cl]
        if len(sub) == 0:
            continue
        log.info(
            "%s: n=%d  med_age=%.1f days  fresh_rate=%.2f  had_prior=%.2f",
            cl, len(sub),
            sub["wallet_age_days"].median() if "wallet_age_days" in sub else 0,
            sub["is_likely_fresh"].mean(),
            sub["had_prior_activity"].mean(),
        )


if __name__ == "__main__":
    main()
