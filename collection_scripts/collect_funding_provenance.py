"""
collect_funding_provenance.py
-----------------------------
Collect creator wallet funding history from Solana RPC.

For a stratified sample of creator wallets (200 per K-means cluster = 800 total),
we find incoming SOL transfers that occurred BEFORE the creator's first token
launch on Pump.fun.  This reveals whether High-Velocity Bot wallets share common
funders — evidence of coordinated production infrastructure.

Algorithm per wallet:
  1. Find first_launch_ts (from collected_ai_scores.csv).
  2. Call getSignaturesForAddress(wallet, limit=100) → up to 100 recent tx sigs.
  3. Filter sigs with blockTime < first_launch_ts.
  4. For each matching sig: call getTransaction to find incoming SOL transfers
     (postBalance[wallet_idx] > preBalance[wallet_idx] by >= MIN_SOL_LAMPORTS).
  5. Record funder wallet, amount, and timing.

Outputs -> data/processed/
  creator_funding_provenance.csv  -- one row per funding event
  funder_network_stats.csv        -- per-funder: how many creators funded

Usage:
  python collect_funding_provenance.py [--rpc-url URL] [--sample-per-cluster N]

Estimated run time: ~2-3 hours for 800 wallets.
Safe to interrupt and resume (progress tracked in funding_provenance_progress.csv).
"""

from __future__ import annotations

import argparse
import csv
import json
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
            Path(__file__).parent.parent / "data" / "raw" / "funding_provenance_log.txt",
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
OUT_PROV     = PROC_DIR / "creator_funding_provenance.csv"
OUT_FUNDER   = PROC_DIR / "funder_network_stats.csv"
PROGRESS_CSV = RAW_DIR / "funding_provenance_progress.csv"
RAW_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_RPC          = "https://api.mainnet-beta.solana.com"
REQUEST_DELAY        = 0.40     # seconds between RPC calls
BACKOFF_429          = 45       # seconds to sleep on rate limit
CHECKPOINT_EVERY     = 50       # wallets between progress flushes
MIN_SOL_LAMPORTS     = 5_000_000  # 0.005 SOL minimum to count as a funding event
MAX_PRE_LAUNCH_SIGS  = 100      # max signatures to check before first launch

CLUSTER_ORDER   = ["High-Velocity Bots", "Passive Launchers", "AI-Content Creators", "Organic Creators"]
KMEANS_K        = 4; KMEANS_SEED = 42; KMEANS_N_INIT = 20
KMEANS_FEATURES = ["log_vel", "empty_rate", "frac_ai", "desc_diversity"]

PROV_FIELDS = [
    "creator_wallet", "cluster", "first_launch_ts",
    "funder_wallet", "lamports_received", "sol_received",
    "funding_blocktime", "seconds_before_launch",
    "funding_tx_signature",
]


# ── Cluster assignment (same logic as analyze_continuous.py) ──────────────────

def build_cluster_map() -> pd.DataFrame:
    scores = pd.read_csv(SCORES_CSV, usecols=["creator_wallet", "desc_ai_score"],
                         low_memory=False)
    scores["desc_ai_score"] = pd.to_numeric(scores["desc_ai_score"], errors="coerce").fillna(0.0)
    frac_ai = (
        scores.groupby("creator_wallet")["desc_ai_score"]
        .apply(lambda x: (x > 0).mean()).rename("frac_ai").reset_index()
    )
    creator = pd.read_csv(CREATOR_CSV, usecols=["creator_wallet", "empty_rate",
                                                  "desc_diversity"], low_memory=False)
    creator.columns = [c.strip() for c in creator.columns]
    creator["empty_rate"]     = pd.to_numeric(creator["empty_rate"],     errors="coerce").fillna(0.0).clip(0, 1)
    creator["desc_diversity"] = pd.to_numeric(creator["desc_diversity"], errors="coerce").fillna(0.0).clip(0, 1)
    creator = creator.merge(frac_ai, on="creator_wallet", how="left")
    creator["frac_ai"] = creator["frac_ai"].fillna(0.0)
    if CREATOR_SUM.exists():
        csum = pd.read_csv(CREATOR_SUM, usecols=["creator_wallet", "tokens_created", "active_days"],
                           low_memory=False)
        csum["active_days"] = pd.to_numeric(csum["active_days"], errors="coerce").fillna(1).clip(lower=1)
        csum["vel_dune"]    = pd.to_numeric(csum["tokens_created"], errors="coerce").fillna(0) / csum["active_days"]
        creator = creator.merge(csum[["creator_wallet", "vel_dune"]], on="creator_wallet", how="left")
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
    hv = cs.loc[remaining,"med_vel"].idxmax(); name_map[hv]="High-Velocity Bots"; remaining.remove(hv)
    ai = cs.loc[remaining,"med_frac_ai"].idxmax(); name_map[ai]="AI-Content Creators"; remaining.remove(ai)
    org= cs.loc[remaining,"med_empty"].idxmin(); name_map[org]="Organic Creators"; remaining.remove(org)
    name_map[remaining[0]]="Passive Launchers"
    creator["cluster"] = creator["_raw"].map(name_map)
    return creator[["creator_wallet","cluster"]].drop_duplicates("creator_wallet")


# ── RPC helpers ───────────────────────────────────────────────────────────────

def rpc_post(session: requests.Session, rpc_url: str, method: str,
             params: list) -> Optional[dict]:
    payload = {"jsonrpc": "2.0", "id": 1, "method": method, "params": params}
    for attempt in range(3):
        try:
            r = session.post(rpc_url, json=payload, timeout=20)
            if r.status_code == 429:
                log.warning("Rate limited — sleeping %ds", BACKOFF_429)
                time.sleep(BACKOFF_429)
                continue
            if r.status_code != 200:
                log.debug("RPC %s → %d", method, r.status_code)
                return None
            data = r.json()
            if "error" in data:
                log.debug("RPC %s error: %s", method, data["error"])
                return None
            return data.get("result")
        except Exception as exc:
            log.debug("RPC %s attempt %d exception: %s", method, attempt, exc)
            time.sleep(2 * (attempt + 1))
    return None


def get_signatures(session, rpc_url, wallet, limit=100):
    """Return list of {signature, blockTime} dicts."""
    result = rpc_post(session, rpc_url, "getSignaturesForAddress",
                      [wallet, {"limit": limit, "commitment": "finalized"}])
    time.sleep(REQUEST_DELAY)
    if not result:
        return []
    return [{"signature": r["signature"], "blockTime": r.get("blockTime")}
            for r in result if r.get("blockTime")]


def get_incoming_sol(session, rpc_url, sig, creator_wallet) -> Optional[dict]:
    """
    Fetch a transaction and check if it transferred SOL into creator_wallet.
    Returns dict with funder_wallet, lamports_received, or None.
    """
    result = rpc_post(session, rpc_url, "getTransaction", [
        sig,
        {"encoding": "json", "maxSupportedTransactionVersion": 0,
         "commitment": "finalized"},
    ])
    time.sleep(REQUEST_DELAY)
    if not result:
        return None

    meta = result.get("meta") or {}
    tx   = result.get("transaction") or {}
    msg  = tx.get("message") or {}

    # Get account keys (static + loaded writable/readonly for versioned txs)
    account_keys = msg.get("accountKeys") or []
    # For versioned txs, extra keys may be in meta.loadedAddresses
    loaded = meta.get("loadedAddresses") or {}
    account_keys = (
        list(account_keys)
        + list(loaded.get("writable") or [])
        + list(loaded.get("readonly") or [])
    )

    # Find creator wallet index
    creator_idx = None
    for i, key in enumerate(account_keys):
        k = key if isinstance(key, str) else key.get("pubkey", "")
        if k == creator_wallet:
            creator_idx = i
            break
    if creator_idx is None:
        return None

    pre_bals  = meta.get("preBalances")  or []
    post_bals = meta.get("postBalances") or []
    if creator_idx >= len(pre_bals) or creator_idx >= len(post_bals):
        return None

    lamports = post_bals[creator_idx] - pre_bals[creator_idx]
    if lamports < MIN_SOL_LAMPORTS:
        return None

    # Find sender: account with the largest SOL decrease
    sender_idx, max_decrease = 0, 0
    for i, (pre, post) in enumerate(zip(pre_bals, post_bals)):
        if i == creator_idx:
            continue
        dec = pre - post
        if dec > max_decrease:
            max_decrease = dec
            sender_idx = i

    funder = ""
    if sender_idx < len(account_keys):
        k = account_keys[sender_idx]
        funder = k if isinstance(k, str) else k.get("pubkey", "")

    return {
        "funder_wallet":     funder,
        "lamports_received": lamports,
        "sol_received":      round(lamports / 1e9, 6),
        "signature":         sig,
    }


# ── Progress tracking ─────────────────────────────────────────────────────────

def load_progress() -> set:
    if not PROGRESS_CSV.exists():
        return set()
    try:
        return set(pd.read_csv(PROGRESS_CSV)["creator_wallet"].tolist())
    except Exception:
        return set()


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rpc-url", default=DEFAULT_RPC)
    parser.add_argument("--sample-per-cluster", type=int, default=200)
    args = parser.parse_args()

    log.info("=" * 60)
    log.info("Creator Funding Provenance Collection")
    log.info("=" * 60)

    # ── Load first launch timestamp per creator ───────────────────────────────
    log.info("Loading first-launch timestamps ...")
    scores = pd.read_csv(SCORES_CSV, usecols=["creator_wallet", "created_timestamp"],
                         low_memory=False)
    scores["created_timestamp"] = pd.to_numeric(scores["created_timestamp"], errors="coerce")
    first_launch = (
        scores.dropna(subset=["created_timestamp"])
        .groupby("creator_wallet")["created_timestamp"]
        .min()
        .reset_index()
        .rename(columns={"created_timestamp": "first_launch_ms"})
    )
    first_launch["first_launch_ts"] = first_launch["first_launch_ms"] / 1000  # → seconds

    # ── Build cluster map + sample ────────────────────────────────────────────
    log.info("Building cluster assignments ...")
    cluster_map = build_cluster_map()
    sample_list = []
    for cl in CLUSTER_ORDER:
        pool = cluster_map[cluster_map["cluster"] == cl]["creator_wallet"].tolist()
        n    = min(args.sample_per_cluster, len(pool))
        # Prioritize High-Velocity Bots sample for maximum insight
        rng  = np.random.default_rng(42)
        chosen = rng.choice(pool, size=n, replace=False).tolist()
        sample_list.extend([{"creator_wallet": w, "cluster": cl} for w in chosen])
        log.info("  %s: %d wallets sampled", cl, n)

    sample_df = pd.DataFrame(sample_list)
    sample_df = sample_df.merge(first_launch, on="creator_wallet", how="left")
    sample_df = sample_df.dropna(subset=["first_launch_ts"])
    log.info("  %d wallets with first-launch timestamps", len(sample_df))

    # ── Resume ────────────────────────────────────────────────────────────────
    done = load_progress()
    remaining = sample_df[~sample_df["creator_wallet"].isin(done)]
    log.info("  %d already done, %d remaining", len(done), len(remaining))

    prov_mode = "a" if OUT_PROV.exists() else "w"
    prog_mode = "a" if PROGRESS_CSV.exists() else "w"

    session = requests.Session()
    session.headers.update({"Content-Type": "application/json"})

    n_processed = 0

    with (
        open(OUT_PROV, prov_mode, newline="", encoding="utf-8") as prov_f,
        open(PROGRESS_CSV, prog_mode, newline="", encoding="utf-8") as prog_f,
    ):
        prov_writer = csv.DictWriter(prov_f, fieldnames=PROV_FIELDS)
        if prov_mode == "w":
            prov_writer.writeheader()

        prog_writer = csv.writer(prog_f)
        if prog_mode == "w":
            prog_writer.writerow(["creator_wallet"])

        total = len(remaining)
        for idx, row in remaining.iterrows():
            wallet      = row["creator_wallet"]
            cluster     = row["cluster"]
            launch_ts_s = row["first_launch_ts"]

            log.info("[%d/%d] %s  (%s)", n_processed + 1, total, wallet[:12], cluster)

            # Step 1: get signatures
            sigs = get_signatures(session, args.rpc_url, wallet, limit=MAX_PRE_LAUNCH_SIGS)
            pre_launch = [s for s in sigs if s["blockTime"] < launch_ts_s]
            log.info("  %d sigs total, %d before launch", len(sigs), len(pre_launch))

            # Step 2: for each pre-launch sig, check for incoming SOL
            funding_events = 0
            for sig_info in pre_launch:
                incoming = get_incoming_sol(session, args.rpc_url,
                                            sig_info["signature"], wallet)
                if incoming is None:
                    continue
                funding_events += 1
                prov_writer.writerow({
                    "creator_wallet":       wallet,
                    "cluster":              cluster,
                    "first_launch_ts":      launch_ts_s,
                    "funder_wallet":        incoming["funder_wallet"],
                    "lamports_received":    incoming["lamports_received"],
                    "sol_received":         incoming["sol_received"],
                    "funding_blocktime":    sig_info["blockTime"],
                    "seconds_before_launch": round(launch_ts_s - sig_info["blockTime"], 1),
                    "funding_tx_signature": incoming["signature"],
                })

            log.info("  → %d funding events found", funding_events)

            prog_writer.writerow([wallet])
            n_processed += 1

            if n_processed % CHECKPOINT_EVERY == 0:
                prov_f.flush()
                prog_f.flush()
                log.info("  [checkpoint] %d/%d wallets processed", n_processed, total)

        prov_f.flush()
        prog_f.flush()

    log.info("Collection complete: %d wallets processed", n_processed)

    # ── Post-process: funder network stats ────────────────────────────────────
    if OUT_PROV.exists() and OUT_PROV.stat().st_size > 100:
        log.info("Computing funder network stats ...")
        prov = pd.read_csv(OUT_PROV)
        funder_stats = (
            prov.groupby("funder_wallet")
            .agg(
                n_creators_funded   =("creator_wallet", "nunique"),
                clusters_funded     =("cluster", lambda x: "|".join(sorted(set(x)))),
                total_sol_sent      =("sol_received", "sum"),
                mean_seconds_before =("seconds_before_launch", "mean"),
            )
            .sort_values("n_creators_funded", ascending=False)
            .reset_index()
        )
        funder_stats.to_csv(OUT_FUNDER, index=False)
        log.info("Funder network saved: %s", OUT_FUNDER)
        log.info("Top funders:\n%s", funder_stats.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
