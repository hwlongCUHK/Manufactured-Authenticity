"""
probe_endpoints.py — Test new endpoint candidates for collectability.

Run: python probe_endpoints.py
Requires PUMPFUN_JWT in environment.
"""

import json
import os
import sys
import time
import requests

JWT = os.environ.get("PUMPFUN_JWT", "").strip()
if not JWT:
    sys.exit("Set PUMPFUN_JWT first.")

BASE_V3  = "https://frontend-api-v3.pump.fun"
BASE_ADV = "https://advanced-api-v2.pump.fun"

HEADERS = {
    "Authorization": f"Bearer {JWT}",
    "Accept": "application/json",
    "Origin": "https://pump.fun",
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
}

# Real samples from existing output CSVs
MINT_A    = "F8gQg9YZyy2kQr9j27J1XrWpsL2SAakKZo9TGcDQpump"
MINT_B    = "pKA7AQxEDdWt6mo215a5Kt8838pijmJC2ZWqEztjD1C"
WALLET_A  = "bwamJzztZsepfkteWRChggmXuiiCQvpLqPietdNfSXa"   # 20 272 tokens
WALLET_B  = "8inTY66csRNgKNtGhqGhd4odAV2VeJBDcRVuF7UE3Eeh"  # 165 tokens


def probe_post(label: str, url: str, body: object) -> dict:
    time.sleep(0.7)
    post_headers = {**HEADERS, "Content-Type": "application/json"}
    try:
        r = requests.post(url, headers=post_headers, json=body, timeout=20)
        status = r.status_code
        try:
            resp = r.json()
        except Exception:
            resp = r.text[:300]

        if isinstance(resp, list):
            summary = f"list[{len(resp)}]"
            keys = list(resp[0].keys()) if resp else []
        elif isinstance(resp, dict):
            summary = f"dict keys={list(resp.keys())[:8]}"
            keys = list(resp.keys())
        else:
            summary = repr(resp)[:120]
            keys = []

        print(f"\n{'─'*60}")
        print(f"[{status}] {label}")
        print(f"  URL    : {url}")
        print(f"  Body   : {json.dumps(body, default=str)[:200]}")
        print(f"  Shape  : {summary}")
        if keys:
            print(f"  Fields : {keys[:15]}")
        if isinstance(resp, list) and resp:
            print(f"  Item[0]: {json.dumps(resp[0], default=str)[:400]}")
        elif isinstance(resp, dict) and status == 200:
            print(f"  Resp   : {json.dumps(resp, default=str)[:400]}")
        return {"status": status, "body": resp, "ok": status == 200}
    except Exception as e:
        print(f"\n[ERR] {label}: {e}")
        return {"status": 0, "body": None, "ok": False}


def probe(label: str, url: str, params: dict = None) -> dict:
    time.sleep(0.7)
    try:
        r = requests.get(url, headers=HEADERS, params=params, timeout=20)
        status = r.status_code
        try:
            body = r.json()
        except Exception:
            body = r.text[:300]

        # Summarise what came back
        if isinstance(body, list):
            summary = f"list[{len(body)}]"
            keys = list(body[0].keys()) if body else []
        elif isinstance(body, dict):
            summary = f"dict keys={list(body.keys())[:8]}"
            keys = list(body.keys())
        else:
            summary = repr(body)[:120]
            keys = []

        print(f"\n{'─'*60}")
        print(f"[{status}] {label}")
        print(f"  URL    : {url}")
        if params:
            print(f"  Params : {params}")
        print(f"  Shape  : {summary}")
        if keys:
            print(f"  Fields : {keys[:15]}")
        # Show first item if list
        if isinstance(body, list) and body:
            print(f"  Item[0]: {json.dumps(body[0], default=str)[:400]}")
        elif isinstance(body, dict) and status == 200:
            print(f"  Body   : {json.dumps(body, default=str)[:400]}")
        return {"status": status, "body": body, "ok": status == 200}
    except Exception as e:
        print(f"\n[ERR] {label}: {e}")
        return {"status": 0, "body": None, "ok": False}


# ── EXISTING baseline (sanity check) ──────────────────────────────────────────
print("\n" + "="*60)
print("BASELINE — existing collector endpoints")
print("="*60)
probe("GET /coins/{mint}",       f"{BASE_V3}/coins/{MINT_A}",       {"sync": "true"})
probe("GET /trades/all/{mint}",  f"{BASE_V3}/trades/all/{MINT_A}",  {"limit": 3, "offset": 0, "minimumSize": 0})
probe("GET /sol-price",          f"{BASE_V3}/sol-price")

# ── NEW CANDIDATES ─────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("NEW CANDIDATES")
print("="*60)

# A1: Comment / reply layer
probe("GET /replies/{mint} (MINT_A)",
      f"{BASE_V3}/replies/{MINT_A}",
      {"limit": 10, "offset": 0, "user": "", "reverseOrder": "false"})

probe("GET /replies/{mint} (MINT_B — has reply_count=4)",
      f"{BASE_V3}/replies/{MINT_B}",
      {"limit": 10, "offset": 0, "user": "", "reverseOrder": "false"})

probe("GET /replies/user-replies/{address} (WALLET_A mega-operator)",
      f"{BASE_V3}/replies/user-replies/{WALLET_A}",
      {"limit": 10, "offset": 0})

# A2: Candlestick / price trajectory
probe("GET /candlesticks/{mint} timeframe=60 (1-min candles)",
      f"{BASE_V3}/candlesticks/{MINT_A}",
      {"offset": 0, "limit": 10, "timeframe": 60})

probe("GET /candlesticks/{mint} timeframe=1 (try smallest)",
      f"{BASE_V3}/candlesticks/{MINT_B}",
      {"offset": 0, "limit": 10, "timeframe": 1})

# A3: Top holder concentration  (advanced-api-v2)
probe("GET advanced /coins/top-holders-and-sol-balance/{mint}",
      f"{BASE_ADV}/coins/top-holders-and-sol-balance/{MINT_A}")

probe("GET advanced /coins/top-holders-and-sol-balance/{mint} (MINT_B)",
      f"{BASE_ADV}/coins/top-holders-and-sol-balance/{MINT_B}")

# A4: Operator profile / user data
probe("GET /users/{id} (WALLET_A mega-operator)",
      f"{BASE_V3}/users/{WALLET_A}")

probe("GET /users/{id} (WALLET_B mid-operator)",
      f"{BASE_V3}/users/{WALLET_B}")

# A5: Follow graph
probe("GET /following/{userId} (WALLET_A)",
      f"{BASE_V3}/following/{WALLET_A}")

probe("GET /following/followers/{id} (WALLET_A)",
      f"{BASE_V3}/following/followers/{WALLET_A}")

# A6: Like signals
probe("GET /likes/{targetId} (MINT_B — has replies)",
      f"{BASE_V3}/likes/{MINT_B}")

# A7: Meta / narrative tags
probe("GET /metas/current",
      f"{BASE_V3}/metas/current")

probe("GET /metas/search",
      f"{BASE_V3}/metas/search",
      {"term": "ai"})

# A8: Trade count (cheap screener)
probe("GET /trades/count/{mint}",
      f"{BASE_V3}/trades/count/{MINT_A}",
      {"minimumSize": 0})

# A9: User-created coins (per-operator mint list)
probe("GET /coins/user-created-coins/{userId} (WALLET_A)",
      f"{BASE_V3}/coins/user-created-coins/{WALLET_A}",
      {"limit": 5, "offset": 0, "includeNsfw": "true"})

print("\n" + "="*60)
print("ROUND 2 — unprobed candidates")
print("="*60)

# B1: Wallet token balances (do operators hold their own tokens?)
probe("GET /balances/{address} (WALLET_A mega-operator)",
      f"{BASE_V3}/balances/{WALLET_A}",
      {"offset": 0, "limit": 10, "minBalance": 0})

probe("GET /balances/{address} (WALLET_B mid-operator)",
      f"{BASE_V3}/balances/{WALLET_B}",
      {"offset": 0, "limit": 10, "minBalance": 0})

# B2: Operator activity timeline
probe("GET /timeline/{userId} (WALLET_A)",
      f"{BASE_V3}/timeline/{WALLET_A}")

probe("GET /timeline/{userId} (WALLET_B)",
      f"{BASE_V3}/timeline/{WALLET_B}")

# B3: Mutual-follow rings between operators
probe("GET /following/mutuals/{id} (WALLET_A)",
      f"{BASE_V3}/following/mutuals/{WALLET_A}")

probe("GET /following/mutuals/{id} (WALLET_B)",
      f"{BASE_V3}/following/mutuals/{WALLET_B}")

# B4: Social-to-financial coupling
#   "trades on MINT_A made by users that WALLET_B follows"
probe("GET /trades/followsUserId/{mint} (MINT_A, followsUserId=WALLET_B)",
      f"{BASE_V3}/trades/followsUserId/{MINT_A}",
      {"followsUserId": WALLET_B, "limit": 10, "offset": 0, "minimumSize": 0})

probe("GET /trades/followsUserId/count/{mint} (MINT_A, followsUserId=WALLET_B)",
      f"{BASE_V3}/trades/followsUserId/count/{MINT_A}",
      {"followsUserId": WALLET_B, "minimumSize": 0})

# B5: Pump.fun wallet screening / risk signal
probe("GET /check/{address} (WALLET_A mega-operator)",
      f"{BASE_V3}/check/{WALLET_A}")

probe("GET /check/{address} (WALLET_B mid-operator)",
      f"{BASE_V3}/check/{WALLET_B}")

# B6: Bulk POST endpoints (efficiency)
probe_post("POST /replies/mints (bulk replies for [MINT_A, MINT_B])",
           f"{BASE_V3}/replies/mints",
           {"mints": [MINT_A, MINT_B]})

probe_post("POST adv /coins/mints (bulk coin fetch)",
           f"{BASE_ADV}/coins/mints",
           {"mints": [MINT_A, MINT_B]})

probe_post("POST adv /coins/metadatas (bulk metadata fetch)",
           f"{BASE_ADV}/coins/metadatas",
           {"mints": [MINT_A, MINT_B]})

print("\n" + "="*60)
print("PROBE COMPLETE")
print("="*60)
