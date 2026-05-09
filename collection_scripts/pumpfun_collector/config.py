"""
Pump.fun API collector — configuration.

All tunable parameters live here so the scripts stay config-driven.
Secrets (JWT / wallet / signature) are read from environment variables;
never hard-code them.
"""

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

# ── API ────────────────────────────────────────────────────────────────────────
BASE_URL = "https://frontend-api-v3.pump.fun"

COMMON_HEADERS = {
    "Accept": "application/json",
    "Origin": "https://pump.fun",
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
}

# ── Auth — supply these via environment or .env file ──────────────────────────
#   PUMPFUN_JWT            pre-captured JWT (skip login step entirely)
#   PUMPFUN_WALLET         wallet address for login
#   PUMPFUN_SIGNATURE      signature for login
#   PUMPFUN_MESSAGE        message that was signed
JWT_ENV_KEY       = "PUMPFUN_JWT"
WALLET_ENV_KEY    = "PUMPFUN_WALLET"
SIGNATURE_ENV_KEY = "PUMPFUN_SIGNATURE"
MESSAGE_ENV_KEY   = "PUMPFUN_MESSAGE"

# ── Rate limiting ──────────────────────────────────────────────────────────────
REQUEST_DELAY_SEC    = 0.6   # polite delay between requests (avoid 429)
RETRY_DELAY_SEC      = 5.0   # wait after a 429 / 5xx before retrying
MAX_RETRIES          = 4
TIMEOUT_SEC          = 30

# ── Pagination ─────────────────────────────────────────────────────────────────
TRADES_LIMIT         = 200   # max buyers per /trades/all/{mint} page
TRADES_MAX_PAGES     = 10    # max pages per token  (200 × 10 = 2 000 trades)

# ── Sampling strategy ──────────────────────────────────────────────────────────
# For Analysis 1 (wallet overlap): sample from the TOP N bot-farm operators
# by tokens_created — these have the deepest trade histories and the
# strongest manufactured-diversity signal.
BOT_FARM_THRESHOLD   = 100   # tokens_created >= this → bot-farm label
ANALYSIS1_N_TOKENS   = 50    # how many bot-farm operator tokens to fetch buyers for
                              # (start small; each token can cost ~10 API calls)

# For Analysis 2+3 (bonding curve + metadata): same token list as Analysis 1
# so the three datasets are aligned by mint address.

# ── Paths ──────────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR     = PROJECT_ROOT / "pumpfun_data"
OUTPUT_DIR   = Path(__file__).resolve().parent / "output"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# individual output files
BUYERS_CSV        = OUTPUT_DIR / "token_buyers.csv"
BONDING_CSV       = OUTPUT_DIR / "bonding_curve.csv"
METADATA_CSV      = OUTPUT_DIR / "token_metadata.csv"
WALLET_OVERLAP_CSV = OUTPUT_DIR / "wallet_overlap_analysis.csv"
PROGRESS_FILE     = OUTPUT_DIR / ".progress.json"   # checkpoint so we can resume
