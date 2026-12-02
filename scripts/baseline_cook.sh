#!/usr/bin/env bash
# Zero baseline cook launcher (Agreed Research Direction).
# Fresh init, 100% standard starts, no curriculum gate steering, step checkpoints.
# Does NOT warm-start from Run #2. Leaves Run #4 curriculum launcher untouched.
#
# Safety: refuses to run the full cook unless ZERO_BASELINE_CONFIRM=1.
# Default dry-run only prints the command.
#
# Locked experiment knobs (review compute budget in wiki
# "Baseline experiment — full config" before confirming):
#   checkpoint window = 64 optimizer updates (exact)
#   arena = 100 games every 5 checkpoints, same sims as self-play
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"
export PYTHONPATH="${REPO_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

ZERO_OUTPUT_DIR="${ZERO_OUTPUT_DIR:-./checkpoints_baseline}"
ZERO_SIMULATIONS="${ZERO_SIMULATIONS:-128}"
ZERO_GAMES="${ZERO_GAMES:-8}"
ZERO_TIME_LIMIT_HOURS="${ZERO_TIME_LIMIT_HOURS:-24}"
ZERO_CHECKPOINT_EVERY_UPDATES="${ZERO_CHECKPOINT_EVERY_UPDATES:-64}"
ZERO_KEEP_CHECKPOINTS="${ZERO_KEEP_CHECKPOINTS:-40}"
ZERO_ARENA_GAMES="${ZERO_ARENA_GAMES:-100}"
ZERO_ARENA_EVERY="${ZERO_ARENA_EVERY:-5}"
ZERO_ITERATIONS="${ZERO_ITERATIONS:-200}"
ZERO_BATCH_SIZE="${ZERO_BATCH_SIZE:-256}"
ZERO_EPOCHS="${ZERO_EPOCHS:-40}"

if [[ -n "${ZERO_RESUME_FROM:-}" || -n "${ZERO_SEED_WEIGHTS:-}" ]]; then
  echo "baseline_cook: refusing ZERO_RESUME_FROM / ZERO_SEED_WEIGHTS (no warm-start)." >&2
  exit 1
fi

CMD=(
  "${PYTHON_BIN}" -m tabula.pipeline
  --train-starts standard
  --no-resume
  --no-curriculum-gate
  --mate-exam-every 0
  --checkpoint-every-updates "${ZERO_CHECKPOINT_EVERY_UPDATES}"
  --keep-checkpoints "${ZERO_KEEP_CHECKPOINTS}"
  --arena-games "${ZERO_ARENA_GAMES}"
  --arena-every "${ZERO_ARENA_EVERY}"
  --simulations "${ZERO_SIMULATIONS}"
  --games "${ZERO_GAMES}"
  --iterations "${ZERO_ITERATIONS}"
  --batch-size "${ZERO_BATCH_SIZE}"
  --epochs "${ZERO_EPOCHS}"
  --time-limit-hours "${ZERO_TIME_LIMIT_HOURS}"
  --output-dir "${ZERO_OUTPUT_DIR}"
  --no-tui
)

echo "Baseline cook command:"
printf ' %q' "${CMD[@]}"
echo
echo "Rough budget: ${ZERO_ITERATIONS} checkpoints × ${ZERO_CHECKPOINT_EVERY_UPDATES} updates;"
echo "  arena ${ZERO_ARENA_GAMES} games every ${ZERO_ARENA_EVERY} checkpoints @ ${ZERO_SIMULATIONS} sims."

if [[ "${ZERO_BASELINE_CONFIRM:-}" != "1" ]]; then
  echo "Dry-run only. Set ZERO_BASELINE_CONFIRM=1 to launch (compute-intensive)."
  exit 0
fi

exec "${CMD[@]}"
