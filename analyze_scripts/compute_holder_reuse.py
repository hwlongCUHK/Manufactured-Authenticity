"""
compute_holder_reuse.py
-----------------------
Compute wallet reuse statistics from already-collected top-holder data.
No new API calls required — uses data/raw/top_holders_sample.csv.

For each token, we know which wallets hold tokens (top-20 holders).
Key questions:
  1. Do the same wallets appear as top holders across multiple tokens
     from the same creator?  (same_creator_holder_overlap)
  2. Do the same wallets appear across tokens from different creators
     in the same cluster?  (cross_creator_holder_reuse)

Variables produced:
  Token-level (token_holder_overlap.csv):
    token_address, cluster, creator_wallet,
    same_creator_holder_overlap  -- frac of this token's holders that also
                                    hold another token from the same creator
    top1_is_creator              -- top-1 holder == creator wallet

  Cluster-level (holder_reuse_by_cluster.csv):
    cluster, n_tokens, mean_same_creator_overlap,
    mean_cross_cluster_overlap, top1_is_creator_rate,
    unique_holder_wallets, total_holder_slots,
    wallet_reuse_rate  -- unique_wallets / total_slots (lower = more reuse)

Outputs -> data/processed/
  token_holder_overlap.csv
  holder_reuse_by_cluster.csv
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

ROOT         = Path(__file__).parent.parent
RAW_DIR      = ROOT / "data" / "raw"
PROC_DIR     = ROOT / "data" / "processed"
HOLDERS_CSV  = RAW_DIR / "top_holders_sample.csv"
SCORES_CSV   = PROC_DIR / "collected_ai_scores.csv"
CREATOR_CSV  = PROC_DIR / "creator_profiles.csv"
CREATOR_SUM  = ROOT / "data" / "raw" / "pumpfun_data" / "creator_summary.csv"
OUT_TOKEN    = PROC_DIR / "token_holder_overlap.csv"
OUT_CLUSTER  = PROC_DIR / "holder_reuse_by_cluster.csv"
PROC_DIR.mkdir(parents=True, exist_ok=True)

CLUSTER_ORDER = [
    "High-Velocity Bots", "Passive Launchers",
    "AI-Content Creators", "Organic Creators",
]
KMEANS_K = 4; KMEANS_SEED = 42; KMEANS_N_INIT = 20
KMEANS_FEATURES = ["log_vel", "empty_rate", "frac_ai", "desc_diversity"]


# ── Re-use the same cluster assignment logic as analyze_continuous.py ─────────

def build_cluster_map() -> pd.DataFrame:
    scores = pd.read_csv(SCORES_CSV, usecols=["token_address", "creator_wallet",
                                               "desc_ai_score"], low_memory=False)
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
        med_vel     =("vel_dune", "median"),
        med_frac_ai =("frac_ai",  "median"),
        med_empty   =("empty_rate", "median"),
    )
    remaining = list(cs.index); name_map: dict = {}
    hv = cs.loc[remaining, "med_vel"].idxmax()
    name_map[hv] = "High-Velocity Bots"; remaining.remove(hv)
    ai = cs.loc[remaining, "med_frac_ai"].idxmax()
    name_map[ai] = "AI-Content Creators"; remaining.remove(ai)
    org = cs.loc[remaining, "med_empty"].idxmin()
    name_map[org] = "Organic Creators"; remaining.remove(org)
    name_map[remaining[0]] = "Passive Launchers"

    creator["cluster"] = creator["_raw"].map(name_map)
    return creator[["creator_wallet", "cluster"]].drop_duplicates("creator_wallet")


def main() -> None:
    log.info("Loading holder data from %s", HOLDERS_CSV)
    holders = pd.read_csv(
        HOLDERS_CSV, header=None,
        names=[
            "token_address", "quadrant", "creator_wallet",
            "empty_rate", "frac_ai", "holder_count",
            "is_complete", "rank", "holder_wallet",
            "raw_amount", "pct_supply", "collected_at",
        ],
        low_memory=False,
    )
    log.info("  %d holder rows, %d unique tokens, %d unique holder wallets",
             len(holders), holders["token_address"].nunique(),
             holders["holder_wallet"].nunique())

    log.info("Building cluster assignments ...")
    cluster_map = build_cluster_map()
    holders = holders.merge(cluster_map, on="creator_wallet", how="left")
    holders = holders.dropna(subset=["cluster"])
    holders = holders[holders["cluster"].isin(CLUSTER_ORDER)]
    log.info("  %d rows after cluster join", len(holders))

    # ── Token-level: same-creator holder overlap ──────────────────────────────
    log.info("Computing same-creator holder overlap ...")

    # For each creator, collect the set of all holder wallets across all their tokens
    creator_holder_sets = (
        holders.groupby("creator_wallet")["holder_wallet"]
        .apply(set)
        .to_dict()
    )

    token_rows = []
    for token, grp in holders.groupby("token_address"):
        creator = grp["creator_wallet"].iloc[0]
        cluster = grp["cluster"].iloc[0]
        my_holders = set(grp["holder_wallet"])
        creator_all = creator_holder_sets.get(creator, set())

        # Same-creator overlap: fraction of MY holders that appear in OTHER tokens from same creator
        other_tokens = creator_all - my_holders   # wallets in other tokens
        if len(my_holders) > 0:
            overlap = len(my_holders & other_tokens) / len(my_holders)
        else:
            overlap = np.nan

        # Is top-1 holder the creator themselves?
        top1_row = grp.sort_values("rank").iloc[0]
        top1_is_creator = (top1_row["holder_wallet"] == creator)

        token_rows.append({
            "token_address":            token,
            "creator_wallet":           creator,
            "cluster":                  cluster,
            "n_holders":                len(my_holders),
            "same_creator_holder_overlap": round(overlap, 4) if not np.isnan(overlap) else np.nan,
            "top1_is_creator":          bool(top1_is_creator),
        })

    token_df = pd.DataFrame(token_rows)
    token_df.to_csv(OUT_TOKEN, index=False)
    log.info("Saved token-level: %s (%d rows)", OUT_TOKEN, len(token_df))

    # ── Cluster-level summary ─────────────────────────────────────────────────
    log.info("Computing cluster-level reuse stats ...")

    rows = []
    all_wallets      = set(holders["holder_wallet"])
    total_holder_slots = len(holders)
    unique_all       = len(all_wallets)

    for cl in CLUSTER_ORDER:
        cl_holders = holders[holders["cluster"] == cl]
        cl_tokens  = token_df[token_df["cluster"] == cl]
        if len(cl_holders) == 0:
            continue

        cl_wallets = cl_holders["holder_wallet"]
        unique_cl  = cl_wallets.nunique()
        total_cl   = len(cl_wallets)
        reuse_rate = 1 - (unique_cl / total_cl) if total_cl > 0 else np.nan

        rows.append({
            "cluster":                   cl,
            "n_tokens":                  cl_tokens["token_address"].nunique(),
            "n_holders_total":           total_cl,
            "unique_holder_wallets":     unique_cl,
            "wallet_reuse_rate":         round(reuse_rate, 4),
            "mean_same_creator_overlap": round(cl_tokens["same_creator_holder_overlap"].mean(), 4),
            "top1_is_creator_rate":      round(cl_tokens["top1_is_creator"].mean(), 4),
        })

    cluster_df = pd.DataFrame(rows)
    cluster_df.to_csv(OUT_CLUSTER, index=False)
    log.info("Saved cluster-level: %s", OUT_CLUSTER)
    log.info("\n%s", cluster_df.to_string(index=False))


if __name__ == "__main__":
    main()
