"""
auth.py — JWT acquisition for the Pump.fun v3 API.

Priority order
--------------
1.  PUMPFUN_JWT env var      — already have a JWT (fastest, no login needed)
2.  PUMPFUN_WALLET + PUMPFUN_SIGNATURE + PUMPFUN_MESSAGE env vars
    → POST /auth/login to exchange a signed wallet message for a JWT
3.  Neither set → raise a clear error with instructions.

Usage
-----
    from auth import get_jwt
    jwt = get_jwt()   # str  (raises RuntimeError if nothing is configured)
"""

import logging
import os

import requests

from config import BASE_URL, COMMON_HEADERS, TIMEOUT_SEC
from config import JWT_ENV_KEY, WALLET_ENV_KEY, SIGNATURE_ENV_KEY, MESSAGE_ENV_KEY

logger = logging.getLogger(__name__)


# ── Public API ─────────────────────────────────────────────────────────────────

def get_jwt() -> str:
    """
    Return a valid JWT string.

    Tries env-var first (PUMPFUN_JWT), then attempts wallet-sign login,
    then raises RuntimeError with actionable instructions.
    """
    # 1. Pre-supplied JWT
    jwt = os.environ.get(JWT_ENV_KEY, "").strip()
    if jwt:
        logger.info("Using pre-supplied JWT from %s", JWT_ENV_KEY)
        return jwt

    # 2. Login via wallet signature
    wallet    = os.environ.get(WALLET_ENV_KEY, "").strip()
    signature = os.environ.get(SIGNATURE_ENV_KEY, "").strip()
    message   = os.environ.get(MESSAGE_ENV_KEY, "").strip()

    if wallet and signature and message:
        logger.info("Logging in via wallet signature for %s…", wallet[:8] + "…")
        return _login(wallet, signature, message)

    # 3. Nothing configured
    raise RuntimeError(
        "\n\n"
        "══════════════════════════════════════════════════════════════\n"
        " Pump.fun API auth not configured.  Set ONE of:\n\n"
        "  Option A — pre-captured JWT (easiest):\n"
        "    export PUMPFUN_JWT='eyJhbGci...'\n\n"
        "  Option B — wallet-sign flow:\n"
        "    export PUMPFUN_WALLET='<your Solana wallet address>'\n"
        "    export PUMPFUN_SIGNATURE='<base58 signature>'\n"
        "    export PUMPFUN_MESSAGE='<message you signed>'\n\n"
        "  How to get a JWT from browser devtools:\n"
        "    1. Open pump.fun and log in.\n"
        "    2. DevTools → Application → Local Storage → pump.fun\n"
        "       look for 'token' or 'jwt'.\n"
        "    3. Or: Network tab → filter 'auth/login' → Response → copy token.\n"
        "══════════════════════════════════════════════════════════════\n"
    )


# ── Internals ──────────────────────────────────────────────────────────────────

def _login(wallet: str, signature: str, message: str) -> str:
    """POST /auth/login and return the JWT token string."""
    url = f"{BASE_URL}/auth/login"
    headers = {**COMMON_HEADERS, "Content-Type": "application/json"}
    payload = {"wallet": wallet, "signature": signature, "message": message}

    resp = requests.post(url, headers=headers, json=payload, timeout=TIMEOUT_SEC)

    if resp.status_code == 200:
        data = resp.json()
        token = data.get("token") or data.get("accessToken") or data.get("jwt")
        if token:
            logger.info("Login successful. Token expires in %s.", data.get("expiresIn"))
            return token
        raise RuntimeError(f"Login succeeded (200) but no token in response: {data}")

    raise RuntimeError(
        f"Login failed: HTTP {resp.status_code}\n{resp.text[:400]}"
    )
