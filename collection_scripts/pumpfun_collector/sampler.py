"""
sampler.py — Select target tokens for enrichment from existing CSV data.

Strategy
--------
We want tokens that are most useful for the three paper analyses:

  Analysis 1 — Manufactured buyer diversity
    Sample tokens from the TOP bot-farm operators (by tokens_created) so we
    have many tokens per operator.  Wallet overlap across tokens *from the same
    operator* is the smoking gun.

  Analysis 2 — Bonding-curve exploitation
    Same tokens as Analysis 1 (coins/{mint} also returns bonding-curve state).

  Analysis 3 — Manufactured social signals
    Same tokens — coins/{mint} also returns twitter/telegram/website/image.

The creator_summary.csv gives us creator wallet → tokens_created.
We need actual mint addresses.  Since creator_summary.csv does not contain
mint addresses (it is aggregated at the wallet level), we derive them from
the top operators list for targeted API sampling:
    GET /coins/latest? — returns recent mints; we filter by creator
or
    We pick a set of known high-volume creator wallets and fetch recent
    mints via /coins/latest filtering on 'creator' field.

A simpler fallback that works without a separate mint DB:
    Fetch /coins/latest (returns the 50 most recent tokens overall),
    then from those pull the creator's wallet and check if that creator
    is in our bot-farm set.  Repeat across pages to build a sample.

This module implements the direct lookup of bot-farm operators → their tokens.
"""

import csv
import json
import logging
from pathlib import Path
from typing import Dict, List, Set, Tuple

import pandas as pd

from config import (
    DATA_DIR, BOT_FARM_THRESHOLD, ANALYSIS1_N_TOKENS, PROGRESS_FILE
)
from client import PumpfunClient

logger = logging.getLogger(__name__)


# ── Load existing data ─────────────────────────────────────────────────────────

def load_botfarm_operators() -> pd.DataFrame:
    """
    Load creator_summary.csv and return only bot-farm rows (≥ BOT_FARM_THRESHOLD).
    Sorted descending by tokens_created so the top operators come first.
    """
    path = DATA_DIR / "creator_summary.csv"
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()

    # Normalise column names in case of variations
    col_map = {
        "creator_wallet": "creator_wallet",
        "tokens_created": "tokens_created",
    }
    df = df.rename(columns={c: col_map.get(c, c) for c in df.columns})

    botfarm = (
        df[df["tokens_created"] >= BOT_FARM_THRESHOLD]
        .sort_values("tokens_created", ascending=False)
        .reset_index(drop=True)
    )
    logger.info(
        "Loaded %d bot-farm operators (≥%d tokens) from creator_summary.csv",
        len(botfarm), BOT_FARM_THRESHOLD
    )
    return botfarm


def load_botfarm_wallet_set() -> Set[str]:
    """Return the set of bot-farm creator wallet addresses."""
    return set(load_botfarm_operators()["creator_wallet"].tolist())


# ── Mint sampling strategies ───────────────────────────────────────────────────

def sample_mints_via_latest_feed(
    client: PumpfunClient,
    botfarm_wallets: Set[str],
    target_n: int = ANALYSIS1_N_TOKENS,
    max_pages: int = 300,
) -> List[Dict]:
    """
    Paginate GET /coins?sort=created_timestamp&order=DESC and collect tokens
    whose creator is in botfarm_wallets.

    Each returned dict: {mint, creator, tokens_created_by_creator, name, symbol}
    """
    collected: List[Dict] = []
    seen_mints: Set[str] = set()
    seen_creators: Set[str] = set()
    page_size = 50

    # Load token-count lookup for enrichment
    op_df = load_botfarm_operators().set_index("creator_wallet")["tokens_created"]

    logger.info("Scanning /coins (created_timestamp DESC) for %d bot-farm tokens…", target_n)

    for page in range(max_pages):
        offset = page * page_size
        try:
            coins = client.get_coins_page(
                offset=offset, limit=page_size,
                sort="created_timestamp", order="DESC"
            )
        except Exception as exc:
            logger.warning("Page %d (offset %d) fetch failed: %s — stopping scan",
                           page, offset, exc)
            break

        if not coins:
            logger.info("Empty page at offset %d — reached end of feed", offset)
            break

        for coin in coins:
            mint    = coin.get("mint") or ""
            creator = coin.get("creator") or ""

            if not mint or mint in seen_mints:
                continue
            seen_mints.add(mint)

            if creator in botfarm_wallets:
                tokens_created = int(op_df.get(creator, 0))
                collected.append({
                    "mint": mint,
                    "creator": creator,
                    "tokens_created_by_creator": tokens_created,
                    "name":   coin.get("name", ""),
                    "symbol": coin.get("symbol", ""),
                })
                seen_creators.add(creator)

                if len(collected) >= target_n:
                    logger.info(
                        "Reached target %d bot-farm tokens from %d distinct creators.",
                        target_n, len(seen_creators)
                    )
                    return collected

        if page % 20 == 0 and page > 0:
            logger.info(
                "  Scanned %d pages (%d coins), %d bot-farm tokens found…",
                page + 1, (page + 1) * page_size, len(collected)
            )

    logger.info(
        "Scan complete: found %d bot-farm tokens from %d operators "
        "(target was %d, scanned %d pages).",
        len(collected), len(seen_creators), target_n, page + 1
    )
    return collected


def sample_mints_direct(
    client: PumpfunClient,
    botfarm_df: pd.DataFrame,
    n_operators: int = 5,
    tokens_per_op: int = 10,
) -> List[Dict]:
    """
    Direct strategy: for the top N operators, search /coins/latest and filter by creator.

    Since the API does not expose a per-creator listing endpoint (in the public docs),
    we rely on the latest feed but bias collection toward the top operators by
    checking creator field.  If the operator is very recent/active, their tokens
    will appear in the feed quickly.

    This returns up to n_operators × tokens_per_op mints, guaranteed to come
    from a known set of top operators.  Useful when you need ≥2 tokens per
    operator to measure wallet overlap.
    """
    top_ops = botfarm_df.head(n_operators)["creator_wallet"].tolist()
    target = n_operators * tokens_per_op
    botfarm_set = set(top_ops)

    logger.info(
        "Direct sampling: targeting %d operators × %d tokens each = %d mints",
        n_operators, tokens_per_op, target
    )
    return sample_mints_via_latest_feed(
        client, botfarm_set, target_n=target, max_pages=600
    )


# ── Progress checkpoint ────────────────────────────────────────────────────────

def save_mint_list(mints: List[Dict], path: Path = PROGRESS_FILE) -> None:
    with open(path, "w") as f:
        json.dump({"mints": mints}, f, indent=2)
    logger.info("Saved %d mints to checkpoint %s", len(mints), path)


def load_mint_list(path: Path = PROGRESS_FILE) -> List[Dict]:
    if not path.exists():
        return []
    with open(path) as f:
        data = json.load(f)
    return data.get("mints", [])
