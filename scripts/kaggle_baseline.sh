#!/usr/bin/env bash
# Zero baseline cook — Kaggle launcher (Agreed Research Direction control).
#
# Differs from scripts/kaggle_overnight.sh (Run #4 curriculum):
#   - 100% standard starts, curriculum gate OFF, mate-exam steering OFF
#   - NEVER warm-starts from Run #2 / ZERO_RESUME_FROM / ZERO_SEED_WEIGHTS
#   - Cold start: fresh random init (--no-resume)
#   - Session continue: only from THIS experiment's own checkpoints in
#     ZERO_OUTPUT_DIR (or an explicit ZERO_CONTINUE_INPUT copy into it)
#
# Locked knobs match wiki "Baseline experiment — full config":
#   8 games/window @ 128 sims, 64 updates/window, arena 40 every 10, wall cap.
#
# Does NOT launch unless you run this script. Dry-run:
#   ZERO_BASELINE_CONFIRM=0 bash scripts/kaggle_baseline.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"
export PYTHONPATH="${REPO_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

# Kaggle defaults; override locally if needed.
ZERO_OUTPUT_DIR="${ZERO_OUTPUT_DIR:-/kaggle/working/checkpoints_baseline}"
ZERO_SIMULATIONS="${ZERO_SIMULATIONS:-128}"
ZERO_GAMES="${ZERO_GAMES:-8}"
ZERO_TIME_LIMIT_HOURS="${ZERO_TIME_LIMIT_HOURS:-8}"
ZERO_CHECKPOINT_EVERY_UPDATES="${ZERO_CHECKPOINT_EVERY_UPDATES:-64}"
ZERO_KEEP_CHECKPOINTS="${ZERO_KEEP_CHECKPOINTS:-40}"
ZERO_ARENA_GAMES="${ZERO_ARENA_GAMES:-40}"
ZERO_ARENA_EVERY="${ZERO_ARENA_EVERY:-10}"
ZERO_ITERATIONS="${ZERO_ITERATIONS:-200}"
ZERO_BATCH_SIZE="${ZERO_BATCH_SIZE:-256}"
ZERO_EPOCHS="${ZERO_EPOCHS:-40}"
ZERO_MIN_FREE_GB="${ZERO_MIN_FREE_GB:-1.0}"
# Optional: path to a *previous baseline kernel output* to copy into working.
# Must contain weights_iter_*.pt from this control — never a Run #2 seed dir.
ZERO_CONTINUE_INPUT="${ZERO_CONTINUE_INPUT:-}"

if [[ -n "${ZERO_RESUME_FROM:-}" || -n "${ZERO_SEED_WEIGHTS:-}" ]]; then
  echo "kaggle_baseline: refusing ZERO_RESUME_FROM / ZERO_SEED_WEIGHTS (no foreign warm-start)." >&2
  echo "  For multi-session continue, set ZERO_CONTINUE_INPUT=/kaggle/input/<prior-baseline-output>." >&2
  exit 1
fi

mkdir -p "${ZERO_OUTPUT_DIR}" "${ZERO_OUTPUT_DIR}/pgn_dumps" "${ZERO_OUTPUT_DIR}/replay" "${ZERO_OUTPUT_DIR}/snapshots"

copy_continue_input() {
  local src="$1"
  local dst="$2"
  if [[ ! -d "${src}" ]]; then
    echo "kaggle_baseline: ZERO_CONTINUE_INPUT is not a directory: ${src}" >&2
    exit 2
  fi
  if ! compgen -G "${src}/weights_iter_*.pt" > /dev/null \
    && [[ ! -f "${src}/latest_weights.pt" ]]; then
    echo "kaggle_baseline: ZERO_CONTINUE_INPUT has no baseline checkpoints: ${src}" >&2
    exit 2
  fi
  echo "Copying prior baseline artifacts from ${src} → ${dst}"
  # Weights + champion + metrics/logs; do not pull unrelated input datasets.
  shopt -s nullglob
  local f
  for f in \
    "${src}"/weights_iter_*.pt \
    "${src}"/latest_weights.pt \
    "${src}"/champion_weights.pt \
    "${src}"/metrics.jsonl \
    "${src}"/pipeline.log \
    "${src}"/baseline_*.log \
    "${src}"/*.json
  do
    [[ -e "$f" ]] || continue
    cp -n "$f" "${dst}/" 2>/dev/null || cp "$f" "${dst}/"
  done
  if [[ -d "${src}/replay" ]]; then
    mkdir -p "${dst}/replay"
    cp -an "${src}/replay/." "${dst}/replay/" 2>/dev/null || true
  fi
  if [[ -d "${src}/snapshots" ]]; then
    mkdir -p "${dst}/snapshots"
    cp -an "${src}/snapshots/." "${dst}/snapshots/" 2>/dev/null || true
  fi
  shopt -u nullglob
}

if [[ -n "${ZERO_CONTINUE_INPUT}" ]]; then
  if compgen -G "${ZERO_OUTPUT_DIR}/weights_iter_*.pt" > /dev/null; then
    echo "Working dir already has checkpoints; skipping ZERO_CONTINUE_INPUT copy."
  else
    copy_continue_input "${ZERO_CONTINUE_INPUT}" "${ZERO_OUTPUT_DIR}"
  fi
fi

HAS_LOCAL_CKPT=0
if compgen -G "${ZERO_OUTPUT_DIR}/weights_iter_*.pt" > /dev/null \
  || [[ -f "${ZERO_OUTPUT_DIR}/latest_weights.pt" ]]; then
  HAS_LOCAL_CKPT=1
fi

if [[ "${HAS_LOCAL_CKPT}" -eq 0 ]]; then
  echo "Cold start: wiping replay/ for a clean baseline buffer."
  rm -rf "${ZERO_OUTPUT_DIR}/replay"
  mkdir -p "${ZERO_OUTPUT_DIR}/replay"
fi

RESUME_ARGS=()
MODE_LABEL=""
if [[ "${HAS_LOCAL_CKPT}" -eq 1 ]]; then
  # Same-experiment continuation: pipeline picks newest in ZERO_OUTPUT_DIR.
  # Do NOT pass --resume-from (baseline refuses foreign seeds).
  # Do NOT pass --no-resume (that rejects a non-empty output dir).
  MODE_LABEL="continue (local checkpoints in ${ZERO_OUTPUT_DIR})"
else
  RESUME_ARGS=(--no-resume)
  MODE_LABEL="fresh init (--no-resume)"
fi

CMD=(
  "${PYTHON_BIN}" -m zero.pipeline
  --train-starts standard
  "${RESUME_ARGS[@]}"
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
  --min-free-gb "${ZERO_MIN_FREE_GB}"
  --output-dir "${ZERO_OUTPUT_DIR}"
  --no-tui
)

echo "=== Zero baseline Kaggle launcher (research control) ==="
echo "REPO_ROOT=${REPO_ROOT}"
echo "PYTHON_BIN=${PYTHON_BIN}"
echo "ZERO_OUTPUT_DIR=${ZERO_OUTPUT_DIR}"
echo "Mode: ${MODE_LABEL}"
echo "Sims=${ZERO_SIMULATIONS} games=${ZERO_GAMES} updates/window=${ZERO_CHECKPOINT_EVERY_UPDATES}"
echo "Arena ${ZERO_ARENA_GAMES} every ${ZERO_ARENA_EVERY} | wall ${ZERO_TIME_LIMIT_HOURS} h"
echo "GPU preflight:"
"${PYTHON_BIN}" - <<'PY'
import torch
print(f"  torch={torch.__version__} cuda_available={torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"  device0={torch.cuda.get_device_name(0)}")
else:
    print("  WARNING: no CUDA — baseline cook on CPU is not the intended Kaggle path.")
PY

echo "Command:"
printf ' %q' "${CMD[@]}"
echo

if [[ "${ZERO_BASELINE_CONFIRM:-}" != "1" ]]; then
  echo "Dry-run only. Set ZERO_BASELINE_CONFIRM=1 to launch on this machine/kernel."
  exit 0
fi

exec "${CMD[@]}"
