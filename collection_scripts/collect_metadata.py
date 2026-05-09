"""
collect_metadata.py
-------------------
Collect token metadata from pump.fun API.

Strategy:
  - Shuffle all creators from creator_summary.csv randomly
  - Fetch 20 tokens per creator via GET /coins?creator=<wallet>
  - Write incrementally with checkpointing (safe to interrupt & resume)
  - Runs until you press Ctrl+C — no hard stop

Usage:
    python collect_metadata.py --jwt YOUR_JWT_TOKEN

Output:
    ../data/collected_metadata.csv   — token records (appended incrementally)
    ../data/collection_progress.csv  — one row per creator attempted (for resume)
    ../data/collection_log.txt       — full run log
"""

from __future__ import annotations

import argparse
import csv
import logging
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import pandas as pd
import requests

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT         = Path(__file__).parent.parent          # botfarm_AIES_ver2/
RAW_DIR      = ROOT / "data" / "raw"
CREATOR_CSV  = RAW_DIR / "pumpfun_data" / "creator_summary.csv"
OUT_CSV      = RAW_DIR / "collected_metadata.csv"
PROGRESS_CSV = RAW_DIR / "collection_progress.csv"
LOG_FILE     = RAW_DIR / "collection_log.txt"

# ── Collection params ─────────────────────────────────────────────────────────
TOKENS_PER_CREATOR = 20

# API
BASE_URL = "https://frontend-api-v3.pump.fun"
REQUEST_DELAY = 0.6       # seconds between GET requests
BACKOFF_ON_429 = 30       # seconds to sleep on rate-limit hit
CHECKPOINT_EVERY = 100    # flush CSV every N creators

# ── Output schema ─────────────────────────────────────────────────────────────
OUTPUT_FIELDS = [
    "token_address", "token_name", "token_ticker", "description",
    "image_uri", "creator_wallet", "tokens_created_by_creator",
    "market_cap", "usd_market_cap", "reply_count",
    "created_timestamp", "is_complete",
    "total_supply", "website", "telegram", "twitter", "nsfw",
]

# ── Logging ───────────────────────────────────────────────────────────────────
RAW_DIR.mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(LOG_FILE, mode="a", encoding="utf-8"),
    ],
)
log = logging.getLogger(__name__)


# ── Session ───────────────────────────────────────────────────────────────────

def make_session(jwt: str) -> requests.Session:
    s = requests.Session()
    s.headers.update({
        "Authorization": f"Bearer {jwt}",
        "Accept": "application/json",
        "Origin": "https://pump.fun",
        "Referer": "https://pump.fun/",
        "User-Agent": (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/124.0.0.0 Safari/537.36"
        ),
    })
    return s


def test_auth(session: requests.Session) -> bool:
    test_mint = "DezXAZ8z7PnrnRJjz3wXBoRgixCa6xjnB7YaB1pPB263"
    try:
        r = session.get(f"{BASE_URL}/coins/{test_mint}", params={"sync": "false"}, timeout=10)
        if r.status_code == 401:
            log.error("JWT rejected (401). Please refresh your token.")
            return False
        log.info(f"Auth OK — status {r.status_code}")
        return True
    except requests.exceptions.ConnectionError as e:
        log.error(f"Cannot reach pump.fun: {e}")
        return False


# ── API call ──────────────────────────────────────────────────────────────────

def fetch_creator_coins(
    session: requests.Session,
    creator_wallet: str,
    limit: int = TOKENS_PER_CREATOR,
) -> List[Dict]:
    """GET /coins?creator=<wallet>&limit=N — returns full coin objects."""
    try:
        r = session.get(
            f"{BASE_URL}/coins",
            params={
                "creator": creator_wallet,
                "limit": limit,
                "offset": 0,
                "includeNsfw": "false",
                "sort": "last_trade_timestamp",
                "order": "DESC",
            },
            timeout=15,
        )
        # Rate-limit handling
        remaining = r.headers.get("x-ratelimit-remaining")
        if remaining is not None and int(remaining) < 10:
            log.warning(f"Rate limit low ({remaining} remaining) — sleeping {BACKOFF_ON_429}s")
            time.sleep(BACKOFF_ON_429)

        if r.status_code == 429:
            log.warning("429 Too Many Requests — sleeping 60s")
            time.sleep(60)
            return []
        if r.status_code == 200:
            data = r.json()
            if isinstance(data, list):
                return data
            return data.get("coins", data.get("tokens", []))
        if r.status_code == 404:
            return []   # creator has no tokens in DB — silent skip
        log.warning(f"  [{creator_wallet[:10]}] status {r.status_code}: {r.text[:80]}")
        return []
    except Exception as e:
        log.debug(f"  [{creator_wallet[:10]}] error: {e}")
        return []


def flatten_coin(coin: Dict, creator_wallet: str, creator_token_count: int) -> Dict:
    return {
        "token_address":              coin.get("mint") or coin.get("address", ""),
        "token_name":                 coin.get("name", ""),
        "token_ticker":               coin.get("symbol") or coin.get("ticker", ""),
        "description":                coin.get("description") or "",
        "image_uri":                  coin.get("image_uri") or coin.get("image", ""),
        "creator_wallet":             creator_wallet,
        "tokens_created_by_creator":  creator_token_count,
        "market_cap":                 coin.get("market_cap", ""),
        "usd_market_cap":             coin.get("usd_market_cap", ""),
        "reply_count":                coin.get("reply_count", ""),
        "created_timestamp":          coin.get("created_timestamp", ""),
        "is_complete":                coin.get("complete", ""),
        "total_supply":               coin.get("total_supply", ""),
        "website":                    coin.get("website", ""),
        "telegram":                   coin.get("telegram", ""),
        "twitter":                    coin.get("twitter", ""),
        "nsfw":                       coin.get("nsfw", ""),
    }


# ── Creator loading & resume ───────────────────────────────────────────────────

def load_creators() -> pd.DataFrame:
    """Load creator_summary.csv and shuffle randomly."""
    df = pd.read_csv(CREATOR_CSV, low_memory=False)
    df.columns = [c.strip() for c in df.columns]

    wallet_col = next(
        (c for c in df.columns if any(k in c.lower() for k in ["wallet", "creator", "address"])),
        df.columns[0],
    )
    count_col = next(
        (c for c in df.columns if any(k in c.lower() for k in ["token", "created", "count"])),
        df.columns[1],
    )
    df = df.rename(columns={wallet_col: "creator_wallet", count_col: "tokens_created"})
    df["tokens_created"] = pd.to_numeric(df["tokens_created"], errors="coerce").fillna(0).astype(int)
    df = df[["creator_wallet", "tokens_created"]].sample(frac=1, random_state=42).reset_index(drop=True)
    log.info(f"Loaded {len(df):,} creators (shuffled)")
    return df


def load_done_wallets() -> set:
    """Return set of creator wallets already in the progress CSV."""
    if not PROGRESS_CSV.exists():
        return set()
    try:
        prog = pd.read_csv(PROGRESS_CSV)
        return set(prog["creator_wallet"].dropna().tolist())
    except Exception:
        return set()


# ── CSV writers ───────────────────────────────────────────────────────────────

def init_output_csv() -> None:
    """Write header row if file doesn't exist yet."""
    if not OUT_CSV.exists():
        with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=OUTPUT_FIELDS).writeheader()


def init_progress_csv() -> None:
    if not PROGRESS_CSV.exists():
        with open(PROGRESS_CSV, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(["creator_wallet", "tokens_fetched", "timestamp"])


def append_tokens(rows: List[Dict]) -> None:
    if not rows:
        return
    with open(OUT_CSV, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=OUTPUT_FIELDS, extrasaction="ignore")
        w.writerows(rows)


def append_progress(creator_wallet: str, tokens_fetched: int) -> None:
    with open(PROGRESS_CSV, "a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow([creator_wallet, tokens_fetched, datetime.now().isoformat()])


# ── Main ──────────────────────────────────────────────────────────────────────

def main(jwt: str) -> None:
    start_time = datetime.now()
    log.info("=" * 60)
    log.info("pump.fun Metadata Collection — runs until Ctrl+C")
    log.info(f"Started: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    log.info("=" * 60)

    session = make_session(jwt)
    if not test_auth(session):
        return

    creators_df = load_creators()
    done = load_done_wallets()
    log.info(f"Already completed: {len(done):,} creators (resuming)")

    init_output_csv()
    init_progress_csv()

    pending_rows: List[Dict] = []
    n_creators_done = 0
    n_tokens_total = 0
    n_empty = 0

    try:
        for _, row in creators_df.iterrows():
            wallet = str(row["creator_wallet"])
            creator_token_count = int(row["tokens_created"])

            if wallet in done:
                continue

            coins = fetch_creator_coins(session, wallet, limit=TOKENS_PER_CREATOR)
            time.sleep(REQUEST_DELAY)

            if coins:
                for coin in coins:
                    flat = flatten_coin(coin, wallet, creator_token_count)
                    if flat["token_address"]:
                        pending_rows.append(flat)
                n_tokens_total += len(coins)
            else:
                n_empty += 1

            append_progress(wallet, len(coins))
            done.add(wallet)
            n_creators_done += 1

            # Checkpoint flush
            if len(pending_rows) >= CHECKPOINT_EVERY * TOKENS_PER_CREATOR:
                append_tokens(pending_rows)
                pending_rows = []

            # Progress log every 100 creators
            if n_creators_done % 100 == 0:
                elapsed = (datetime.now() - start_time).total_seconds()
                rate = n_creators_done / elapsed * 60 if elapsed > 0 else 0
                log.info(
                    f"[{n_creators_done:,}] tokens={n_tokens_total:,}  "
                    f"empty={n_empty}  rate={rate:.1f} creators/min  "
                    f"elapsed={elapsed/3600:.1f}h"
                )

        log.info("All creators exhausted — collection complete.")

    except KeyboardInterrupt:
        log.info("Ctrl+C received — stopping gracefully...")

    finally:
        # Always flush remaining rows on exit
        if pending_rows:
            append_tokens(pending_rows)
        elapsed = (datetime.now() - start_time).total_seconds()
        log.info("=" * 60)
        log.info(f"Creators processed: {n_creators_done:,}")
        log.info(f"Tokens collected:   {n_tokens_total:,}")
        log.info(f"Empty creators:     {n_empty:,}")
        log.info(f"Total runtime:      {elapsed/3600:.2f}h")
        log.info(f"Output → {OUT_CSV}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--jwt", required=True, help="JWT Bearer token")
    args = parser.parse_args()
    main(args.jwt)
