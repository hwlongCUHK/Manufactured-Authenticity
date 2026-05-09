"""
analysis.py — Offline analysis of the collected CSVs.

Run after collect.py has finished.  Produces:
  output/wallet_overlap_analysis.csv  — per-operator overlap statistics
  Prints summary statistics to stdout for direct copy-paste into the paper.

Paper impact mapping
--------------------
  Analysis 1 (buyers)     → "manufactured diversity" numbers
  Analysis 2 (bonding)    → "bonding curve exploitation" quantification
  Analysis 3 (metadata)   → "manufactured legitimacy" dimension

All results use only the CSV files; no API calls needed here.
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from scipy import stats

from config import BUYERS_CSV, BONDING_CSV, METADATA_CSV, WALLET_OVERLAP_CSV, OUTPUT_DIR

logger = logging.getLogger(__name__)

# ── Helpers ────────────────────────────────────────────────────────────────────

def _load(path: Path, name: str) -> Optional[pd.DataFrame]:
    if not path.exists():
        logger.warning("%s not found — skipping %s analysis", path.name, name)
        return None
    df = pd.read_csv(path)
    logger.info("Loaded %s: %d rows", path.name, len(df))
    return df


# ══════════════════════════════════════════════════════════════════════════════
# Analysis 1: Manufactured Buyer Diversity
# ══════════════════════════════════════════════════════════════════════════════

def analysis_wallet_overlap(buyers_df: pd.DataFrame) -> pd.DataFrame:
    """
    For each bot-farm operator, compute:
      - n_tokens_sampled: how many distinct tokens we collected
      - total_buyers: total buy-side wallet addresses across all tokens
      - unique_buyers: distinct wallet addresses
      - overlap_ratio: 1 - (unique_buyers / total_buyers)  [higher = more manufactured]
      - top_buyer_appearances: max times any single wallet appears across tokens
      - pct_wallets_appearing_multiple_times: % of unique wallets seen in >1 token

    High overlap_ratio → the same controlled wallets are buying multiple tokens,
    directly evidencing "manufactured diversity."
    """
    if buyers_df.empty:
        return pd.DataFrame()

    rows = []
    for creator, grp in buyers_df.groupby("creator"):
        tokens = grp["mint"].unique()
        n_tokens = len(tokens)
        if n_tokens < 2:
            continue   # need at least 2 tokens to measure cross-token overlap

        total_buyers = len(grp)
        unique_buyers = grp["buyer_wallet"].nunique()
        overlap_ratio = 1 - (unique_buyers / max(total_buyers, 1))

        # Cross-token wallet frequency
        wallet_token_matrix = (
            grp.groupby(["buyer_wallet", "mint"]).size().unstack(fill_value=0)
        )
        wallet_token_presence = (wallet_token_matrix > 0).sum(axis=1)
        top_buyer_appearances = int(wallet_token_presence.max())
        pct_multi_token = float(
            (wallet_token_presence > 1).sum() / max(len(wallet_token_presence), 1)
        )

        rows.append({
            "creator":                       creator,
            "tokens_created_by_creator":     grp["tokens_created_by_creator"].iloc[0],
            "n_tokens_sampled":              n_tokens,
            "total_buy_trades":              total_buyers,
            "unique_buyer_wallets":          unique_buyers,
            "overlap_ratio":                 round(overlap_ratio, 4),
            "top_buyer_appearances_across_tokens": top_buyer_appearances,
            "pct_wallets_appearing_multiple_tokens": round(pct_multi_token, 4),
        })

    overlap_df = pd.DataFrame(rows).sort_values("overlap_ratio", ascending=False)
    overlap_df.to_csv(WALLET_OVERLAP_CSV, index=False)
    logger.info("Wallet overlap saved to %s", WALLET_OVERLAP_CSV)
    return overlap_df


def print_overlap_summary(overlap_df: pd.DataFrame) -> None:
    if overlap_df.empty:
        print("[Analysis 1] No overlap data (need ≥2 tokens per operator).")
        return

    print("\n" + "═" * 65)
    print("ANALYSIS 1: Manufactured Buyer Diversity")
    print("═" * 65)
    print(f"  Operators with ≥2 sampled tokens:  {len(overlap_df)}")
    print(f"  Median overlap ratio:               {overlap_df['overlap_ratio'].median():.3f}")
    print(f"  Mean  overlap ratio:                {overlap_df['overlap_ratio'].mean():.3f}")
    print(f"  Max overlap ratio:                  {overlap_df['overlap_ratio'].max():.3f}")
    print(f"\n  Top 5 operators by overlap ratio:")
    top5 = overlap_df.head(5)[
        ["creator", "tokens_created_by_creator", "n_tokens_sampled",
         "overlap_ratio", "top_buyer_appearances_across_tokens"]
    ].to_string(index=False)
    print(top5)

    high_overlap = (overlap_df["overlap_ratio"] > 0.3).sum()
    print(f"\n  Operators with overlap_ratio > 0.30: {high_overlap} "
          f"({100*high_overlap/len(overlap_df):.1f}%)")
    print("  → Paper language: 'We directly observe coordinated buying rings:")
    print("    [X]% of sampled bot-farm operators share >30% buyer wallets across tokens.'")
    print("═" * 65)


# ══════════════════════════════════════════════════════════════════════════════
# Analysis 2: Bonding Curve Exploitation
# ══════════════════════════════════════════════════════════════════════════════

def print_bonding_summary(bonding_df: pd.DataFrame) -> None:
    print("\n" + "═" * 65)
    print("ANALYSIS 2: Bonding Curve State")
    print("═" * 65)

    n = len(bonding_df)
    completed = bonding_df["complete"].astype(str).str.lower().isin(["true", "1"])
    koth = bonding_df["king_of_the_hill_timestamp"].notna() & \
           (bonding_df["king_of_the_hill_timestamp"].astype(str) != "")

    print(f"  Tokens sampled:               {n}")
    print(f"  Graduated (complete=True):    {completed.sum()} ({100*completed.mean():.1f}%)")
    print(f"  Reached king-of-the-hill:     {koth.sum()} ({100*koth.mean():.1f}%)")

    # Market cap distribution
    mc = pd.to_numeric(bonding_df["usd_market_cap"], errors="coerce").dropna()
    if not mc.empty:
        print(f"\n  USD market cap (at collection time):")
        print(f"    Median: ${mc.median():,.0f}")
        print(f"    Mean:   ${mc.mean():,.0f}")
        print(f"    Max:    ${mc.max():,.0f}")

    # Reply count (social activity proxy)
    rc = pd.to_numeric(bonding_df["reply_count"], errors="coerce").dropna()
    if not rc.empty:
        print(f"\n  Reply count (on-chain social activity):")
        print(f"    Median: {rc.median():.0f}")
        print(f"    % with 0 replies: {100*(rc == 0).mean():.1f}%")
        print("  → Paper language: 'X% of bot-farm tokens had zero replies,")
        print("    indicating no genuine community engagement.'")

    print("═" * 65)


# ══════════════════════════════════════════════════════════════════════════════
# Analysis 3: Manufactured Legitimacy
# ══════════════════════════════════════════════════════════════════════════════

def print_metadata_summary(meta_df: pd.DataFrame) -> None:
    print("\n" + "═" * 65)
    print("ANALYSIS 3: Token Metadata & Manufactured Social Signals")
    print("═" * 65)

    n = len(meta_df)
    print(f"  Tokens sampled: {n}")

    for field in ["has_twitter", "has_telegram", "has_website"]:
        col = pd.to_numeric(meta_df[field], errors="coerce").fillna(0)
        label = field.replace("has_", "")
        print(f"  Has {label:10s}: {col.sum():4.0f}  ({100*col.mean():.1f}%)")

    score = pd.to_numeric(meta_df["social_score"], errors="coerce").fillna(0)
    print(f"\n  Social score distribution (0 = no links, 3 = all links):")
    for s in [0, 1, 2, 3]:
        cnt = (score == s).sum()
        print(f"    Score {s}: {cnt:4d}  ({100*cnt/max(n,1):.1f}%)")

    desc_len = pd.to_numeric(meta_df["description_len"], errors="coerce").fillna(0)
    print(f"\n  Description length:")
    print(f"    % with empty description: {100*(desc_len == 0).mean():.1f}%")
    print(f"    Median length (non-empty): {desc_len[desc_len > 0].median():.0f} chars")

    print("\n  → Paper language:")
    print("    'X% of bot-farm tokens carried no social links (Twitter/Telegram/website),")
    print("     yet still attracted retail buyers, indicating that the bonding-curve")
    print("     price signal alone is sufficient to manufacture purchase decisions.'")
    print("═" * 65)


# ══════════════════════════════════════════════════════════════════════════════
# Main entry point
# ══════════════════════════════════════════════════════════════════════════════

def run_all_analyses() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(message)s",
        datefmt="%H:%M:%S",
    )

    buyers_df  = _load(BUYERS_CSV,  "wallet overlap")
    bonding_df = _load(BONDING_CSV, "bonding curve")
    meta_df    = _load(METADATA_CSV, "metadata")

    if buyers_df is not None:
        overlap_df = analysis_wallet_overlap(buyers_df)
        print_overlap_summary(overlap_df)

    if bonding_df is not None:
        print_bonding_summary(bonding_df)

    if meta_df is not None:
        print_metadata_summary(meta_df)

    print(f"\nAll analysis output files are in: {OUTPUT_DIR}\n")


if __name__ == "__main__":
    run_all_analyses()
