"""
collect.py — Main orchestration script.

Usage
-----
  # Option A: JWT already captured from browser devtools
  export PUMPFUN_JWT='eyJhbGci...'
  python collect.py

  # Option B: wallet-sign credentials
  export PUMPFUN_WALLET='<address>'
  export PUMPFUN_SIGNATURE='<sig>'
  export PUMPFUN_MESSAGE='<msg>'
  python collect.py

  # Dry-run (test auth + connection only)
  python collect.py --dry-run

  # Collect only specific analyses
  python collect.py --analyses buyers bonding metadata

  # Increase sample size
  python collect.py --n-tokens 100

  # Resume interrupted run (default behaviour)
  python collect.py --resume

Outputs (in pumpfun_collector/output/)
---------------------------------------
  token_buyers.csv           — buyer wallets per token
  bonding_curve.csv          — bonding-curve state snapshot
  token_metadata.csv         — social links + description fields
  wallet_overlap_analysis.csv — computed after collection
  .progress.json             — mint list checkpoint for resumption

Then run:
  python analysis.py         — prints paper-ready statistics to stdout
"""

import argparse
import logging
import sys
from pathlib import Path

# Add the collector directory to sys.path so imports work when running directly
sys.path.insert(0, str(Path(__file__).resolve().parent))

from auth import get_jwt
from client import PumpfunClient, PumpfunAPIError
from sampler import (
    load_botfarm_operators,
    load_botfarm_wallet_set,
    sample_mints_via_latest_feed,
    save_mint_list,
    load_mint_list,
)
from collectors import collect_buyers, collect_bonding_curve, collect_metadata
from analysis import run_all_analyses
from config import ANALYSIS1_N_TOKENS, PROGRESS_FILE


# ── Logging setup ──────────────────────────────────────────────────────────────

def _setup_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s  %(levelname)-8s  %(message)s",
        datefmt="%H:%M:%S",
    )


# ── CLI ────────────────────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Collect Pump.fun API data to enrich the paper."
    )
    p.add_argument(
        "--dry-run", action="store_true",
        help="Authenticate and fetch /sol-price only — no data written."
    )
    p.add_argument(
        "--n-tokens", type=int, default=ANALYSIS1_N_TOKENS,
        help=f"Number of bot-farm tokens to sample (default: {ANALYSIS1_N_TOKENS})."
    )
    p.add_argument(
        "--analyses", nargs="+",
        choices=["buyers", "bonding", "metadata", "all"],
        default=["all"],
        help="Which analyses to run (default: all)."
    )
    p.add_argument(
        "--no-resume", dest="resume", action="store_false",
        help="Start fresh, ignoring any existing output files."
    )
    p.add_argument(
        "--analyze-only", action="store_true",
        help="Skip collection; run analysis.py on existing CSVs."
    )
    p.add_argument(
        "--verbose", "-v", action="store_true",
        help="Enable DEBUG-level logging."
    )
    return p.parse_args()


# ── Main ───────────────────────────────────────────────────────────────────────

def main() -> None:
    args = _parse_args()
    _setup_logging(args.verbose)
    logger = logging.getLogger(__name__)

    # ── Analyze-only mode ──────────────────────────────────────────────────────
    if args.analyze_only:
        logger.info("Analyze-only mode — skipping collection.")
        run_all_analyses()
        return

    # ── Auth ───────────────────────────────────────────────────────────────────
    logger.info("Acquiring JWT…")
    try:
        jwt = get_jwt()
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        sys.exit(1)

    client = PumpfunClient(jwt)

    # ── Connection test ────────────────────────────────────────────────────────
    logger.info("Testing connection: GET /sol-price…")
    try:
        sol_price = client.get_sol_price()
        logger.info("  Connection OK.  SOL price: $%.2f", sol_price)
    except PumpfunAPIError as exc:
        logger.error("Connection test failed: %s", exc)
        if exc.status_code == 401:
            logger.error(
                "401 Unauthorized — your JWT may be expired.  "
                "Capture a fresh one from browser devtools."
            )
        sys.exit(1)

    if args.dry_run:
        logger.info("Dry-run complete.  Exiting.")
        return

    # ── Determine which analyses to run ───────────────────────────────────────
    run_all = "all" in args.analyses
    do_buyers  = run_all or "buyers"  in args.analyses
    do_bonding = run_all or "bonding" in args.analyses
    do_meta    = run_all or "metadata" in args.analyses

    # ── Mint sampling ─────────────────────────────────────────────────────────
    mints = []
    if args.resume:
        mints = load_mint_list()
        if mints:
            logger.info("Loaded %d mints from checkpoint %s", len(mints), PROGRESS_FILE)

    if not mints:
        logger.info("Sampling %d bot-farm tokens from /coins/latest feed…", args.n_tokens)
        botfarm_wallets = load_botfarm_wallet_set()
        mints = sample_mints_via_latest_feed(
            client, botfarm_wallets, target_n=args.n_tokens, max_pages=2000
        )
        if not mints:
            logger.error(
                "Could not find any bot-farm tokens in the latest feed.\n"
                "Possible reasons:\n"
                "  • The live feed has shifted since the study period.\n"
                "  • The bot-farm operators in creator_summary.csv are no longer active.\n"
                "  • Try --n-tokens 200 and a longer scan.\n"
                "  • Alternatively, supply mint addresses directly via the API."
            )
            sys.exit(1)
        save_mint_list(mints)

    logger.info(
        "Working set: %d mints from %d distinct operators.",
        len(mints),
        len({m["creator"] for m in mints})
    )

    # ── Data collection ────────────────────────────────────────────────────────
    if do_buyers:
        logger.info("─" * 60)
        logger.info("COLLECTOR 1: Buyer wallet lists")
        n = collect_buyers(client, mints, resume=args.resume)
        logger.info("Buyer collection done: %d rows", n)

    if do_bonding:
        logger.info("─" * 60)
        logger.info("COLLECTOR 2: Bonding curve state")
        n = collect_bonding_curve(client, mints, resume=args.resume)
        logger.info("Bonding-curve collection done: %d rows", n)

    if do_meta:
        logger.info("─" * 60)
        logger.info("COLLECTOR 3: Token metadata & social signals")
        n = collect_metadata(client, mints, resume=args.resume)
        logger.info("Metadata collection done: %d rows", n)

    # ── Offline analysis ───────────────────────────────────────────────────────
    logger.info("═" * 60)
    logger.info("Running offline analysis…")
    run_all_analyses()


if __name__ == "__main__":
    main()
