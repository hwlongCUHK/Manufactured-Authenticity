#!/usr/bin/env bash
# run_overnight.sh
# ----------------
# Run all data collection and analysis scripts in sequence.
# Safe to interrupt and resume — each script checkpoints its own progress.
#
# Usage:
#   export PUMPFUN_JWT="your_jwt_token_here"   # optional but recommended
#   export RPC_URL="https://your-rpc-url"       # optional; defaults to mainnet-beta
#   bash run_overnight.sh
#
# Estimated total run time:
#   compute_timing_features.py    ~1 min     (pure compute, no network)
#   compute_holder_reuse.py       ~2 min     (pure compute, no network)
#   collect_funding_provenance.py ~2-3 hrs   (800 wallets × RPC calls)
#   collect_early_buyers.py       ~2-3 hrs   (4,000 tokens × Pump.fun API)
#   collect_wallet_lifecycle.py   ~4-5 hrs   (50,895 wallets × RPC calls)
#   -----------------------------------------------------------
#   Total (sequential)            ~9-11 hrs

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG="$SCRIPT_DIR/overnight_run.log"
RPC_URL="${RPC_URL:-https://api.mainnet-beta.solana.com}"
PUMPFUN_JWT="${PUMPFUN_JWT:-}"

log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$LOG"
}

run_step() {
    local label="$1"
    local cmd="$2"
    log "===== START: $label ====="
    local t0=$SECONDS
    if eval "$cmd" >> "$LOG" 2>&1; then
        local elapsed=$(( SECONDS - t0 ))
        log "===== DONE:  $label  (${elapsed}s) ====="
    else
        log "===== FAILED: $label (exit $?) ====="
        log "  Check $LOG for details. Script is safe to re-run (checkpointed)."
        # Do not exit — continue with remaining scripts
    fi
}

log "============================================================"
log "Overnight collection run started"
log "RPC_URL: $RPC_URL"
if [[ -n "$PUMPFUN_JWT" ]]; then
    log "PUMPFUN_JWT: set (${#PUMPFUN_JWT} chars)"
else
    log "PUMPFUN_JWT: NOT SET — Pump.fun API may rate-limit more aggressively"
fi
log "============================================================"

# ── Phase 1: Pure-compute scripts (fast, no network) ──────────────────────────

run_step "compute_timing_features" \
    "python '$SCRIPT_DIR/analyze_scripts/compute_timing_features.py'"

run_step "compute_holder_reuse" \
    "python '$SCRIPT_DIR/analyze_scripts/compute_holder_reuse.py'"

# ── Phase 2: RPC/API collection (slow, resumable) ─────────────────────────────

run_step "collect_funding_provenance" \
    "python '$SCRIPT_DIR/collection_scripts/collect_funding_provenance.py' --rpc-url '$RPC_URL'"

if [[ -n "$PUMPFUN_JWT" ]]; then
    run_step "collect_early_buyers" \
        "python '$SCRIPT_DIR/collection_scripts/collect_early_buyers.py' --pumpfun-jwt '$PUMPFUN_JWT'"
else
    run_step "collect_early_buyers" \
        "python '$SCRIPT_DIR/collection_scripts/collect_early_buyers.py'"
fi

run_step "collect_wallet_lifecycle" \
    "python '$SCRIPT_DIR/collection_scripts/collect_wallet_lifecycle.py' --rpc-url '$RPC_URL'"

# ── Summary ───────────────────────────────────────────────────────────────────

log "============================================================"
log "All steps complete. Output files:"
log "  data/processed/creator_timing_features.csv"
log "  data/processed/token_holder_overlap.csv"
log "  data/processed/holder_reuse_by_cluster.csv"
log "  data/processed/creator_funding_provenance.csv"
log "  data/processed/funder_network_stats.csv"
log "  data/processed/early_buyer_data.csv"
log "  data/processed/early_buyer_stats.csv"
log "  data/processed/creator_wallet_lifecycle.csv"
log "Full log: $LOG"
log "============================================================"
