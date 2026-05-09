"""
collectors.py — Three analysis-specific data collectors.

Each collector accepts a PumpfunClient + list of target mints and writes
one CSV output.  They are designed to be called in sequence from collect.py.

────────────────────────────────────────────────────────────────────────────
 Analysis 1 — Token-level buyer wallet lists  → token_buyers.csv
   /trades/all/{mint}  (paginated)
   Collect every buy-side wallet for each target token.
   The downstream analysis.py computes:
     - Wallet overlap across tokens from the same operator
     - Coordinated buying rings (same wallets appearing in multiple tokens)
     - "Manufactured diversity" ratio

 Analysis 2 — Real-time bonding curve state  → bonding_curve.csv
   /coins/{mint}?sync=true
   Fields: virtual_sol_reserves, virtual_token_reserves, market_cap,
           reply_count, complete, king_of_the_hill_timestamp, usd_market_cap.

 Analysis 3 — Token metadata & social signals  → token_metadata.csv
   /coins/{mint}?sync=true  (same endpoint as Analysis 2, different fields)
   Fields: twitter, telegram, website, description, image_uri, reply_count.
────────────────────────────────────────────────────────────────────────────
"""

import csv
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from config import (
    BUYERS_CSV, BONDING_CSV, METADATA_CSV,
    TRADES_LIMIT, TRADES_MAX_PAGES,
)
from client import PumpfunClient, PumpfunAPIError

logger = logging.getLogger(__name__)


# ── Collector 1: Buyer Wallet Lists ───────────────────────────────────────────

BUYERS_FIELDNAMES = [
    "mint", "creator", "tokens_created_by_creator",
    "trade_rank",     # 1-indexed position in time-ordered trade list
    "buyer_wallet",
    "sol_amount",
    "token_amount",
    "timestamp",
    "is_buy",         # should always be True for buy-side filtering
    "tx_signature",
]


def collect_buyers(
    client: PumpfunClient,
    mints: List[Dict],
    output_path: Path = BUYERS_CSV,
    resume: bool = True,
) -> int:
    """
    For each mint, paginate /trades/all/{mint} and write buy-side trades.

    Parameters
    ----------
    mints : list of dicts with keys {mint, creator, tokens_created_by_creator, …}
    resume : if True, skip mints already in the output file.

    Returns the total number of buyer rows written.
    """
    # Determine already-completed mints for resumption
    done_mints: set = set()
    if resume and output_path.exists():
        with open(output_path, newline="") as f:
            reader = csv.DictReader(f)
            done_mints = {row["mint"] for row in reader}
        logger.info("Resuming: %d mints already in %s", len(done_mints), output_path)

    mode = "a" if done_mints else "w"
    rows_written = 0

    with open(output_path, mode, newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=BUYERS_FIELDNAMES)
        if mode == "w":
            writer.writeheader()

        for i, mint_info in enumerate(mints):
            mint    = mint_info["mint"]
            creator = mint_info.get("creator", "")
            n_tokens = mint_info.get("tokens_created_by_creator", "")

            if mint in done_mints:
                continue

            logger.info("[%d/%d] Fetching buyers for %s (creator %s…)",
                        i + 1, len(mints), mint[:8], creator[:8])

            trade_rank = 0
            for page in range(TRADES_MAX_PAGES):
                offset = page * TRADES_LIMIT
                try:
                    trades = client.get_trades(
                        mint, limit=TRADES_LIMIT, offset=offset, minimum_size=0
                    )
                except PumpfunAPIError as exc:
                    logger.warning("  Trades page %d failed for %s: %s", page, mint[:8], exc)
                    break

                if not trades:
                    break   # no more pages

                buy_trades = [t for t in trades if t.get("is_buy", False)]
                for trade in buy_trades:
                    trade_rank += 1
                    writer.writerow({
                        "mint":                      mint,
                        "creator":                   creator,
                        "tokens_created_by_creator": n_tokens,
                        "trade_rank":                trade_rank,
                        "buyer_wallet":              trade.get("user", ""),
                        "sol_amount":                trade.get("sol_amount", ""),
                        "token_amount":              trade.get("token_amount", ""),
                        "timestamp":                 trade.get("timestamp", ""),
                        "is_buy":                    trade.get("is_buy", True),
                        "tx_signature":              trade.get("signature", ""),
                    })
                    rows_written += 1

                f.flush()   # write to disk after each page

                if len(trades) < TRADES_LIMIT:
                    break   # last page

            logger.info("  → %d buy trades written for %s", trade_rank, mint[:8])

    logger.info("Buyer collection complete: %d rows in %s", rows_written, output_path)
    return rows_written


# ── Collector 2: Bonding Curve State ──────────────────────────────────────────

BONDING_FIELDNAMES = [
    "mint", "creator", "tokens_created_by_creator",
    "name", "symbol",
    "virtual_sol_reserves",
    "virtual_token_reserves",
    "real_sol_reserves",
    "real_token_reserves",
    "market_cap",
    "usd_market_cap",
    "total_supply",
    "reply_count",
    "complete",                   # bool — has it graduated?
    "king_of_the_hill_timestamp", # peak-FOMO moment
    "created_timestamp",
    "collected_at",               # wall-clock time of our API call
]


def collect_bonding_curve(
    client: PumpfunClient,
    mints: List[Dict],
    output_path: Path = BONDING_CSV,
    resume: bool = True,
) -> int:
    """
    For each mint, call /coins/{mint}?sync=true and record bonding-curve state.

    Returns number of rows written.
    """
    done_mints: set = set()
    if resume and output_path.exists():
        with open(output_path, newline="") as f:
            done_mints = {row["mint"] for row in csv.DictReader(f)}
        logger.info("Resuming bonding-curve: %d already done", len(done_mints))

    mode = "a" if done_mints else "w"
    rows_written = 0

    with open(output_path, mode, newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=BONDING_FIELDNAMES)
        if mode == "w":
            writer.writeheader()

        for i, mint_info in enumerate(mints):
            mint    = mint_info["mint"]
            creator = mint_info.get("creator", "")
            if mint in done_mints:
                continue

            logger.info("[%d/%d] Bonding curve for %s…", i + 1, len(mints), mint[:8])

            try:
                coin = client.get_coin(mint, sync=True)
            except PumpfunAPIError as exc:
                logger.warning("  Coin fetch failed for %s: %s", mint[:8], exc)
                continue

            writer.writerow({
                "mint":                      mint,
                "creator":                   creator,
                "tokens_created_by_creator": mint_info.get("tokens_created_by_creator", ""),
                "name":                      coin.get("name", ""),
                "symbol":                    coin.get("symbol", ""),
                "virtual_sol_reserves":      coin.get("virtual_sol_reserves", ""),
                "virtual_token_reserves":    coin.get("virtual_token_reserves", ""),
                "real_sol_reserves":         coin.get("real_sol_reserves", ""),
                "real_token_reserves":       coin.get("real_token_reserves", ""),
                "market_cap":                coin.get("market_cap", ""),
                "usd_market_cap":            coin.get("usd_market_cap", ""),
                "total_supply":              coin.get("total_supply", ""),
                "reply_count":               coin.get("reply_count", ""),
                "complete":                  coin.get("complete", ""),
                "king_of_the_hill_timestamp": coin.get("king_of_the_hill_timestamp", ""),
                "created_timestamp":         coin.get("created_timestamp", ""),
                "collected_at":              time.strftime("%Y-%m-%d %H:%M:%S"),
            })
            f.flush()
            rows_written += 1

    logger.info("Bonding-curve collection complete: %d rows in %s", rows_written, output_path)
    return rows_written


# ── Collector 3: Token Metadata & Social Signals ──────────────────────────────

METADATA_FIELDNAMES = [
    "mint", "creator", "tokens_created_by_creator",
    "name", "symbol",
    "description",
    "image_uri",
    "twitter",
    "telegram",
    "website",
    "reply_count",
    "has_twitter",      # bool flag for analysis
    "has_telegram",
    "has_website",
    "social_score",     # 0-3: count of present social links
    "description_len",  # character length
    "created_timestamp",
    "collected_at",
]


def collect_metadata(
    client: PumpfunClient,
    mints: List[Dict],
    output_path: Path = METADATA_CSV,
    resume: bool = True,
) -> int:
    """
    For each mint, extract social / metadata fields from /coins/{mint}?sync=true.

    Returns number of rows written.
    """
    done_mints: set = set()
    if resume and output_path.exists():
        with open(output_path, newline="") as f:
            done_mints = {row["mint"] for row in csv.DictReader(f)}
        logger.info("Resuming metadata: %d already done", len(done_mints))

    mode = "a" if done_mints else "w"
    rows_written = 0

    with open(output_path, mode, newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=METADATA_FIELDNAMES)
        if mode == "w":
            writer.writeheader()

        for i, mint_info in enumerate(mints):
            mint    = mint_info["mint"]
            creator = mint_info.get("creator", "")
            if mint in done_mints:
                continue

            logger.info("[%d/%d] Metadata for %s…", i + 1, len(mints), mint[:8])

            try:
                coin = client.get_coin(mint, sync=True)
            except PumpfunAPIError as exc:
                logger.warning("  Coin fetch failed for %s: %s", mint[:8], exc)
                continue

            twitter  = coin.get("twitter", "") or ""
            telegram = coin.get("telegram", "") or ""
            website  = coin.get("website", "") or ""
            desc     = coin.get("description", "") or ""

            has_tw = bool(twitter.strip())
            has_tg = bool(telegram.strip())
            has_ws = bool(website.strip())

            writer.writerow({
                "mint":                      mint,
                "creator":                   creator,
                "tokens_created_by_creator": mint_info.get("tokens_created_by_creator", ""),
                "name":                      coin.get("name", ""),
                "symbol":                    coin.get("symbol", ""),
                "description":               desc.replace("\n", " ")[:500],
                "image_uri":                 coin.get("image_uri", ""),
                "twitter":                   twitter,
                "telegram":                  telegram,
                "website":                   website,
                "reply_count":               coin.get("reply_count", ""),
                "has_twitter":               int(has_tw),
                "has_telegram":              int(has_tg),
                "has_website":               int(has_ws),
                "social_score":              int(has_tw) + int(has_tg) + int(has_ws),
                "description_len":           len(desc),
                "created_timestamp":         coin.get("created_timestamp", ""),
                "collected_at":              time.strftime("%Y-%m-%d %H:%M:%S"),
            })
            f.flush()
            rows_written += 1

    logger.info("Metadata collection complete: %d rows in %s", rows_written, output_path)
    return rows_written
