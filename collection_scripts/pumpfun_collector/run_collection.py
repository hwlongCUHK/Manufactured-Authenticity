#!/usr/bin/env python3
"""
run_collection.py — Background-safe runner.

Logs everything to output/collection.log so you can tail -f it.
Reads JWT from the PUMPFUN_JWT env var.
"""
import logging
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import OUTPUT_DIR

# ── File + console logging ─────────────────────────────────────────────────────
log_path = OUTPUT_DIR / "collection.log"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.FileHandler(log_path, mode="a"),
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger(__name__)

# ── Imports after logging is configured ───────────────────────────────────────
from auth import get_jwt
from client import PumpfunClient, PumpfunAPIError
from sampler import (
    load_botfarm_wallet_set,
    sample_mints_via_latest_feed,
    save_mint_list,
    load_mint_list,
)
from collectors import collect_buyers, collect_bonding_curve, collect_metadata
from analysis import run_all_analyses
from config import PROGRESS_FILE

N_TOKENS   = 2000   # target — will collect as many as the feed has
MAX_PAGES  = 3000   # scan up to 3 000 pages of /coins/latest

def main() -> None:
    logger.info("═" * 60)
    logger.info("Pump.fun data collection starting  (log: %s)", log_path)
    logger.info("═" * 60)

    # Auth
    try:
        jwt = get_jwt()
    except RuntimeError as exc:
        logger.error("%s", exc)
        sys.exit(1)

    client = PumpfunClient(jwt)

    # Connection test
    try:
        sol = client.get_sol_price()
        logger.info("Connection OK — SOL price: $%.2f", sol)
    except PumpfunAPIError as exc:
        logger.error("Connection failed: %s", exc)
        sys.exit(1)

    # Load or resume mint list
    mints = load_mint_list()
    if mints:
        logger.info("Resuming: %d mints already in checkpoint", len(mints))
    else:
        logger.info("Sampling up to %d bot-farm tokens (max %d feed pages)…",
                    N_TOKENS, MAX_PAGES)
        wallets = load_botfarm_wallet_set()
        mints = sample_mints_via_latest_feed(
            client, wallets, target_n=N_TOKENS, max_pages=MAX_PAGES
        )
        if not mints:
            logger.error("No bot-farm tokens found in live feed. "
                         "The operators in creator_summary.csv may not be active right now.")
            sys.exit(1)
        save_mint_list(mints)

    n_ops = len({m["creator"] for m in mints})
    logger.info("Working set: %d mints from %d distinct operators", len(mints), n_ops)

    # ── Collector 1: Buyer wallets ─────────────────────────────────────────────
    logger.info("─" * 60)
    logger.info("COLLECTOR 1 — buyer wallet lists (/trades/all/{mint})")
    collect_buyers(client, mints, resume=True)

    # ── Collector 2: Bonding curve ─────────────────────────────────────────────
    logger.info("─" * 60)
    logger.info("COLLECTOR 2 — bonding curve state (/coins/{mint})")
    collect_bonding_curve(client, mints, resume=True)

    # ── Collector 3: Metadata & social signals ─────────────────────────────────
    logger.info("─" * 60)
    logger.info("COLLECTOR 3 — token metadata & social signals (/coins/{mint})")
    collect_metadata(client, mints, resume=True)

    # ── Offline analysis ───────────────────────────────────────────────────────
    logger.info("═" * 60)
    logger.info("Running offline analysis…")
    run_all_analyses()
    logger.info("All done.  Outputs in: %s", OUTPUT_DIR)

if __name__ == "__main__":
    main()
