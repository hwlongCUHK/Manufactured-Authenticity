"""
client.py — Thin HTTP client wrapper for the Pump.fun v3 API.

Features
--------
- Injects Authorization + common headers on every request.
- Transparent retry on 429 (rate-limit) and transient 5xx.
- Polite per-request delay to avoid triggering the rate limiter.
- Raises PumpfunAPIError for non-retryable failures.
"""

import logging
import time
from typing import Any, Dict, Optional

import requests
from requests import Response

from config import (
    BASE_URL, COMMON_HEADERS,
    REQUEST_DELAY_SEC, RETRY_DELAY_SEC, MAX_RETRIES, TIMEOUT_SEC,
)

logger = logging.getLogger(__name__)


class PumpfunAPIError(Exception):
    """Non-retryable HTTP error from the Pump.fun API."""
    def __init__(self, status_code: int, url: str, body: str) -> None:
        self.status_code = status_code
        self.url = url
        self.body = body
        super().__init__(f"HTTP {status_code} from {url}: {body[:200]}")


class PumpfunClient:
    """
    Authenticated session for the Pump.fun frontend-api-v3.

    Parameters
    ----------
    jwt : str
        Bearer token.  Obtain via auth.get_jwt().
    """

    def __init__(self, jwt: str) -> None:
        self._session = requests.Session()
        self._session.headers.update(COMMON_HEADERS)
        self._session.headers["Authorization"] = f"Bearer {jwt}"

    # ── Public methods ─────────────────────────────────────────────────────────

    def get_coin(self, mint: str, sync: bool = True) -> Dict[str, Any]:
        """
        GET /coins/{mint}?sync=true

        Returns coin metadata + current bonding-curve state.
        Fields include: name, symbol, description, twitter, telegram, website,
        image_uri, reply_count, virtual_sol_reserves, virtual_token_reserves,
        usd_market_cap, market_cap, total_supply, created_timestamp, creator,
        complete (bool), raydium_pool, king_of_the_hill_timestamp.
        """
        params = {"sync": "true"} if sync else {}
        return self._get(f"/coins/{mint}", params=params)

    def get_trades(
        self,
        mint: str,
        limit: int = 200,
        offset: int = 0,
        minimum_size: float = 0,
    ) -> list:
        """
        GET /trades/all/{mint}?limit=N&offset=N&minimumSize=0

        Returns a list of trade objects.  Each trade has:
        signature, mint, sol_amount, token_amount, is_buy, user (wallet),
        timestamp, tx_index, username, profile_image, slot.
        """
        params = {
            "limit": limit,
            "offset": offset,
            "minimumSize": minimum_size,
        }
        result = self._get(f"/trades/all/{mint}", params=params)
        # API returns either a list directly or {"trades": [...]}
        if isinstance(result, list):
            return result
        return result.get("trades", result.get("data", []))

    def get_coins_page(
        self,
        offset: int = 0,
        limit: int = 50,
        sort: str = "created_timestamp",
        order: str = "DESC",
        include_nsfw: bool = True,
    ) -> list:
        """
        GET /coins?offset=N&limit=N&sort=created_timestamp&order=DESC

        Returns a list of coin objects — each includes mint, creator,
        virtual_sol_reserves, virtual_token_reserves, market_cap, usd_market_cap,
        real_sol_reserves, real_token_reserves, reply_count, complete,
        twitter, telegram, website, description, image_uri, name, symbol,
        created_timestamp, ath_market_cap, ath_market_cap_timestamp.

        Use offset to paginate: offset=0, 50, 100, 150, …
        """
        params: dict = {
            "offset": offset,
            "limit":  limit,
            "sort":   sort,
            "order":  order,
            "includeNsfw": "true" if include_nsfw else "false",
        }
        result = self._get("/coins", params=params)
        if isinstance(result, list):
            return result
        return result.get("coins", [])

    def get_latest_coins(self, limit: int = 50) -> list:
        """Alias kept for backward-compat; prefer get_coins_page()."""
        return self.get_coins_page(offset=0, limit=limit)

    def get_sol_price(self) -> float:
        """GET /sol-price — no auth required but works with it."""
        data = self._get("/sol-price")
        return float(data.get("solPrice", data.get("price", 0)))

    # ── Internal ───────────────────────────────────────────────────────────────

    def _get(
        self,
        path: str,
        params: Optional[Dict[str, Any]] = None,
    ) -> Any:
        """
        Execute a GET with retry logic.

        Retries on:
          - 429 Too Many Requests   → wait RETRY_DELAY_SEC, then exponential back-off
          - 500/502/503/504         → transient server errors

        Raises PumpfunAPIError on 4xx (except 429) or after exhausting retries.
        """
        url = BASE_URL + path
        time.sleep(REQUEST_DELAY_SEC)   # polite inter-request delay

        for attempt in range(1, MAX_RETRIES + 1):
            try:
                resp: Response = self._session.get(
                    url, params=params, timeout=TIMEOUT_SEC
                )
            except requests.exceptions.RequestException as exc:
                if attempt == MAX_RETRIES:
                    raise PumpfunAPIError(0, url, str(exc)) from exc
                wait = RETRY_DELAY_SEC * attempt
                logger.warning("Network error (attempt %d/%d): %s — retrying in %.1fs",
                               attempt, MAX_RETRIES, exc, wait)
                time.sleep(wait)
                continue

            if resp.status_code == 200:
                return resp.json()

            if resp.status_code == 429:
                retry_after = float(resp.headers.get("Retry-After", RETRY_DELAY_SEC * attempt))
                logger.warning(
                    "429 rate-limited on %s (attempt %d/%d) — sleeping %.1fs",
                    path, attempt, MAX_RETRIES, retry_after
                )
                time.sleep(retry_after)
                continue

            if resp.status_code in (500, 502, 503, 504):
                wait = RETRY_DELAY_SEC * attempt
                logger.warning(
                    "HTTP %d on %s (attempt %d/%d) — retrying in %.1fs",
                    resp.status_code, path, attempt, MAX_RETRIES, wait
                )
                time.sleep(wait)
                continue

            # Non-retryable error
            raise PumpfunAPIError(resp.status_code, url, resp.text)

        raise PumpfunAPIError(0, url, f"Exhausted {MAX_RETRIES} retries")
