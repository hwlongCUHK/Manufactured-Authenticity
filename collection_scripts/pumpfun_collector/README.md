# Pump.fun API Collector

Collects live data from the Pump.fun API to strengthen empirical claims in the paper.

## API bases

| Base URL | Purpose |
|----------|---------|
| `https://frontend-api-v3.pump.fun` | Coins, trades, replies, users, follow graph, likes |
| `https://advanced-api-v2.pump.fun` | Top-holder concentration (requires separate base URL) |

---

## Analyses

All seven analyses were live-probed against the API before inclusion. Endpoints marked ❌ below returned 404 for every token tested — including high-market-cap tokens — and are excluded.

| # | Analysis | Endpoint | Base | Paper claim |
|---|----------|----------|------|-------------|
| 1 | Buyer wallet overlap | `GET /trades/all/{mint}` | v3 | "Manufactured diversity" — shared buyers across operator's tokens |
| 2 | Bonding curve state | `GET /coins/{mint}?sync=true` | v3 | Quantifies bonding-curve exploitation (Discussion §4.2) |
| 3 | Token metadata & social signals | `GET /coins/{mint}?sync=true` | v3 | "Manufactured legitimacy" dimension of CIB framing |
| 4 | Token reply / comment layer | `GET /replies/{mint}` | v3 | First direct evidence of manufactured social commentary |
| 5 | Top holder concentration | `GET /coins/top-holders-and-sol-balance/{mint}` | **adv-v2** | HHI across bot-farm vs control tokens |
| 6 | Operator social profile | `GET /users/{id}` | v3 | Profile incompleteness as operator signal |
| 7 | Follower graph | `GET /following/followers/{id}` + `GET /following/{id}` | v3 | Follow-graph characteristics of mega-operators |
| 8 | Operator token holdings | `GET /balances/{address}` | v3 | Do operators retain their own tokens post-launch? |

### Bulk endpoints (efficiency — use instead of per-mint loops)

| Endpoint | Base | Notes |
|----------|------|-------|
| `POST /coins/mints` | **adv-v2** | Batch-fetch up to N coins; body `{"mints": [...]}`. Returns richer fields than v3 `/coins/{mint}`: `numKolsTraded`, `sniperCount`, `bondingCurveProgress`, `holders` |
| `POST /coins/metadatas` | **adv-v2** | Identical response to `/coins/mints`; body same format |

### Dead endpoints (confirmed 404 — do not pursue)

| Endpoint | Status |
|----------|--------|
| `GET /candlesticks/{mint}` | 404 on all tokens |
| `GET /trades/count/{mint}` | 404 |
| `GET /trades/followsUserId/{mint}` | 404 |
| `GET /trades/followsUserId/count/{mint}` | 404 |
| `GET /timeline/{userId}` | 404 |
| `GET /following/mutuals/{id}` | 404 |
| `GET /coins/user-created-coins/{userId}` | 404 |
| `GET /metas/current` | 404 |
| `GET /metas/search` | 404 |
| `GET /replies/user-replies/{address}` | 401 (requires elevated auth) |
| `POST /replies/mints` | 201 with empty body (frontend subscription call, not data) |
| `GET /check/{address}` | 200 but jurisdiction-check only — returns `{"message":"OK"}` for all addresses; not a risk/bot score |

---

## Confirmed response schemas

### Analysis 1 — `/trades/all/{mint}`

```json
{
  "mint": "string",
  "sol_amount": 0.0,
  "token_amount": 0,
  "is_buy": true,
  "user": "string (wallet address)",
  "timestamp": 1700000000,
  "tx_index": 0,
  "username": "string | null",
  "profile_image": "string | null"
}
```

**Sampling note**: `GET /trades/all/{mint}` returns HTTP 404 for tokens with no trade history. The existing `sampler.py` pulls tokens sorted by `created_timestamp DESC`, which returns freshly-launched tokens with ~0 lamports in reserves and zero trades. To get usable trade data, sample tokens with `real_sol_reserves > 1e9` (> 1 SOL) from `bonding_curve.csv`, or filter the `/coins` feed by `usd_market_cap` before collecting trades.

### Analysis 2 & 3 — `/coins/{mint}?sync=true`

Key fields from the coin object:

```json
{
  "mint": "string",
  "name": "string",
  "symbol": "string",
  "description": "string",
  "image_uri": "string",
  "creator": "string (wallet address)",
  "created_timestamp": 1700000000,
  "usd_market_cap": 0.0,
  "real_sol_reserves": 0,
  "virtual_sol_reserves": 0,
  "reply_count": 0,
  "complete": false,
  "twitter": "string | null",
  "telegram": "string | null",
  "website": "string | null",
  "raydium_pool": "string | null"
}
```

### Analysis 4 — `/replies/{mint}`

Params: `limit`, `offset`, `reverseOrder` (default `"false"`).

```json
[
  {
    "id": "string",
    "mint": "string",
    "user": "string (wallet address)",
    "username": "string | null",
    "profile_image": "string | null",
    "text": "string",
    "timestamp": 1700000000,
    "total_likes": 0,
    "liked_by_user": false,
    "is_buy": false,
    "sol_amount": 0.0,
    "file_uri": "string | null",
    "signature": "string | null"
  }
]
```

Returns an empty list `[]` for tokens with no replies. Returns replies for live/recently-active tokens.

### Analysis 5 — `/coins/top-holders-and-sol-balance/{mint}` (advanced-api-v2)

**Base URL**: `https://advanced-api-v2.pump.fun` (not the v3 base).

```json
{
  "topHolders": [
    { "address": "string", "amount": 0 }
  ],
  "solBalance": 0.0,
  "totalHolders": 0
}
```

Use `amount` values to compute HHI. `totalHolders` is the full holder count even when only top-N are returned.

### Analysis 6 — `/users/{id}`

```json
{
  "address": "string",
  "username": "string | null",
  "profile_image": "string | null",
  "bio": "string | null",
  "x_username": "string | null",
  "x_id": "string | null",
  "following": 0,
  "followers": 0,
  "likes_received": 0,
  "mentions_received": 0,
  "last_username_update_timestamp": 0
}
```

Probe findings: mega-operators (≥1,000 tokens) often have no username, no bio, and no linked X account, but may have hundreds of followers — consistent with automated account creation.

### Analysis 8 — `/balances/{address}`

Params: `offset`, `limit`, `minBalance` (filter out dust balances — set to e.g. `1000` to skip near-zero holdings).

```json
[
  {
    "address": "string (wallet)",
    "mint": "string (token mint)",
    "balance": 0,
    "symbol": "string",
    "name": "string",
    "image_uri": "string",
    "market_cap": 0.0,
    "value": 0.0
  }
]
```

Use case: paginate all token holdings for an operator wallet. Cross-reference `mint` values against the operator's own token list to compute self-holding rate.

### Bulk endpoint — `POST /coins/mints` and `POST /coins/metadatas` (advanced-api-v2)

Both endpoints accept `{"mints": ["mint1", "mint2", ...]}` and return identical responses. Use in place of individual `GET /coins/{mint}` calls. Includes fields not present in the v3 per-coin endpoint:

```json
[
  {
    "coinMint": "string",
    "dev": "string (creator wallet)",
    "name": "string",
    "ticker": "string",
    "imageUrl": "string",
    "creationTime": 1700000000000,
    "numHolders": 0,
    "numKolsTraded": 0,
    "marketCap": 0.0,
    "volume": 0.0,
    "currentMarketPrice": 0.0,
    "bondingCurveProgress": 0.0,
    "sniperCount": 0,
    "graduationDate": null,
    "holders": []
  }
]
```

`numKolsTraded` — number of Pump.fun-designated KOLs who traded the token; directly relevant to "manufactured legitimacy" analysis. `sniperCount` — number of snipers at launch; relevant to coordinated-buying analysis. `bondingCurveProgress` — float 0–1, equivalent to `real_sol_reserves / 85_SOL`.



```json
[
  {
    "address": "string",
    "username": "string | null",
    "profile_image": "string | null",
    "followers": 0,
    "timestamp": 1700000000
  }
]
```

Params: `limit`, `offset`. Paginate with offset to collect full follower/following lists.

---

## Setup

```bash
cd pumpfun_collector
uv pip install -r requirements.txt   # or: pip install -r requirements.txt
```

---

## Authentication

Capture the JWT from browser DevTools:

1. Open [pump.fun](https://pump.fun) and connect a wallet.
2. DevTools → Network → filter by `auth`.
3. Find a request to `/auth/login` → Response → copy the `token` field.
4. Or: Application → Local Storage → `https://pump.fun` → look for a `token` key.

```bash
export PUMPFUN_JWT='eyJhbGci...'
```

Alternatively, with wallet signing:

```bash
export PUMPFUN_WALLET='<your Solana wallet address>'
export PUMPFUN_SIGNATURE='<base58 signature>'
export PUMPFUN_MESSAGE='<message you signed>'
```

---

## Quick start

```bash
# Test authentication only (no data written)
python collect.py --dry-run

# Collect 50 bot-farm tokens (default)
python collect.py

# Collect 150 tokens for a larger sample
python collect.py --n-tokens 150

# Resume an interrupted run
python collect.py --resume        # (default; use --no-resume to start fresh)

# Run only specific analyses
python collect.py --analyses buyers metadata replies holders profiles followers holdings

# Re-run analysis on existing CSVs (no API calls)
python collect.py --analyze-only
```

---

## Output files

All outputs go to `pumpfun_collector/output/`:

| File | Analysis | Description |
|------|----------|-------------|
| `token_buyers.csv` | 1 | Buy-side trades: buyer wallet, SOL amount, timestamp |
| `bonding_curve.csv` | 2 | Bonding-curve snapshot: reserves, market cap, graduation status |
| `token_metadata.csv` | 3 | Social links, description, image URI |
| `wallet_overlap_analysis.csv` | 1 | Per-operator cross-token buyer overlap statistics |
| `token_replies.csv` | 4 | Per-reply: user, text, timestamp, total_likes |
| `token_holders.csv` | 5 | Top-holder list per token: address, token amount |
| `token_holders_summary.csv` | 5 | Per-token HHI, total holders, SOL balance |
| `operator_profiles.csv` | 6 | Per-operator: username, followers, likes_received, x_username |
| `operator_followers.csv` | 7 | Per-operator follower list: address, username, timestamp |
| `operator_holdings.csv` | 8 | Per-operator token holdings: mint, balance, market_cap, value |
| `.progress.json` | — | Checkpoint: mint list for resumption |

---

## File structure

```
pumpfun_collector/
├── config.py          — all tunable parameters (thresholds, delays, output paths)
├── auth.py            — JWT acquisition (env-var or wallet-sign)
├── client.py          — HTTP client with retry + rate-limit handling (v3 + adv-v2 bases)
├── sampler.py         — bot-farm token sampling
├── collectors.py      — seven data collectors
├── analysis.py        — offline analysis → paper-ready statistics
├── collect.py         — main orchestration script
├── probe_endpoints.py — endpoint collectability probe (run once to revalidate)
├── requirements.txt
└── output/            — all CSV outputs + checkpoint
```

---

## Design notes

- **Two API bases**: `client.py` supports both `frontend-api-v3.pump.fun` and `advanced-api-v2.pump.fun`. Pass `base="adv"` to `_get()` to use the advanced base (Analysis 5).
- **Polite rate limiting**: 0.6 s delay between requests + exponential back-off on 429.
- **Resumable**: each collector checks which mints are already in the output CSV and skips them.
- **Config-driven**: all parameters (threshold, sample size, delays) are in `config.py`.
- **No secrets in code**: JWT / wallet credentials are read from environment variables only.
- **Sampling for trade data**: `sampler.py` must filter tokens by `real_sol_reserves > 1e9` when collecting buyer data (Analysis 1). Tokens below this threshold have no trade history and will return 404 from `/trades/all/{mint}`.
