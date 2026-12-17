#!/bin/bash
# Usage: bash tools/run_sim_bench.sh [--validate-only | --timed-only] [sim_bench args...]
# Runs the simulation benchmark with finite timeouts:
#   --validate-only : correctness check with Vulkan validation (180 s timeout; run outside render lock)
#   --timed-only    : timed pass waiting for idle GPU (540 s timeout; run on an idle GPU)
#   (default)       : runs validation first, then timed pass
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

MODE="both"
if [ "${1:-}" = "--validate-only" ]; then
    MODE="validate"
    shift
elif [ "${1:-}" = "--timed-only" ]; then
    MODE="timed"
    shift
fi

BIN="${SIM_BENCH_BIN:-build/release/bin/sim_bench}"
FIXTURES="${SIM_BENCH_FIXTURES:-build/sim-fixtures}"
OUT="${SIM_BENCH_OUT:-review/sim-bench}"
mkdir -p "$OUT"

if [ ! -f "$FIXTURES/test_groom.groom" ] || [ ! -f "$FIXTURES/test_cloth.cloth" ]; then
    python3 tools/make_sim_fixtures.py --out "$FIXTURES" --guides 3000 --guide-points 16 --strands 50000 --cloth-preset standard
fi

if [ "$MODE" = "validate" ] || [ "$MODE" = "both" ]; then
    echo "=== Short Vulkan validation check (correctness only, 2+3 frames, 180s timeout) ==="
    timeout --signal=TERM --kill-after=15 180 \
        "$BIN" --fixtures "$FIXTURES" --out "$OUT/val" --warmup 2 --frames 3 --validate "$@"
fi

if [ "$MODE" = "timed" ] || [ "$MODE" = "both" ]; then
    echo "=== Full timed GPU benchmark (waits for idle card via --wait-idle, 540s timeout) ==="
    timeout --signal=TERM --kill-after=15 540 \
        "$BIN" --fixtures "$FIXTURES" --out "$OUT" --warmup 30 --frames 120 --wait-idle --max-wait 300 "$@"
fi
