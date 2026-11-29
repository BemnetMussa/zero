#!/usr/bin/env bash
# Tabula / Zero Kaggle launcher — v4.1 gated curriculum (13-plane eyes).
# Warm-start from Run #2 weights (weights_iter_1465.pt). Bidirectional mate-exam gate.
# Default: ~4.5 h canary. Overnight only if the exam holds.
set -euo pipefail

# Always resolve package root from this script (Kaggle often has PYTHONPATH preset).
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"
export PYTHONPATH="${REPO_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

export ZERO_OUTPUT_DIR="${ZERO_OUTPUT_DIR:-/kaggle/working/checkpoints}"
export TABULA_REPETITION_PENALTY="${TABULA_REPETITION_PENALTY:--0.20}"
ZERO_SIMULATIONS="${ZERO_SIMULATIONS:-128}"
ZERO_TIME_LIMIT_HOURS="${ZERO_TIME_LIMIT_HOURS:-4.5}"
ZERO_GAMES="${ZERO_GAMES:-8}"
KAGGLE_INPUT="${KAGGLE_INPUT:-/kaggle/input}"
# Explicit overrides (either name works).
ZERO_RESUME_FROM="${ZERO_RESUME_FROM:-${ZERO_SEED_WEIGHTS:-}}"
# Preferred Run #2 end weights (v4.1 — do not auto-pick a later 20-plane canary).
ZERO_PREFERRED_SEED="${ZERO_PREFERRED_SEED:-weights_iter_1465.pt}"
# Gate thresholds (mates out of 20).
ZERO_CURRICULUM_UNLOCK_UP="${ZERO_CURRICULUM_UNLOCK_UP:-16}"
ZERO_CURRICULUM_DROP_DOWN="${ZERO_CURRICULUM_DROP_DOWN:-12}"
ZERO_CURRICULUM_UNLOCK_STREAK="${ZERO_CURRICULUM_UNLOCK_STREAK:-2}"

pick_named_checkpoint() {
  # Print the first path under $1 whose basename equals $2.
  local root="$1"
  local name="$2"
  local f
  while IFS= read -r -d '' f; do
    if [[ "$(basename "$f")" == "${name}" ]]; then
      echo "$f"
      return 0
    fi
  done < <(find "$root" -type f -name "${name}" -print0 2>/dev/null)
  return 1
}

pick_newest_iter_checkpoint() {
  # Print the weights_iter_XXXX.pt with the highest iteration number under $1.
  local root="$1"
  local best="" best_n=-1
  local f base num
  while IFS= read -r -d '' f; do
    base="$(basename "$f")"
    [[ "$base" =~ ^weights_iter_([0-9]+)\.pt$ ]] || continue
    num=$((10#${BASH_REMATCH[1]}))
    if (( num > best_n )); then
      best_n=$num
      best="$f"
    fi
  done < <(find "$root" -type f -name 'weights_iter_*.pt' -print0 2>/dev/null)
  if [[ -n "$best" ]]; then
    echo "$best"
    return 0
  fi
  return 1
}

resolve_seed() {
  # 1) Explicit path (best — pin Run #2 end weights yourself)
  if [[ -n "${ZERO_RESUME_FROM}" && -e "${ZERO_RESUME_FROM}" ]]; then
    echo "${ZERO_RESUME_FROM}"
    return 0
  fi
  if [[ ! -d "${KAGGLE_INPUT}" ]]; then
    return 1
  fi

  # 2) Prefer weights_iter_1465.pt (Run #2) so a mounted 20-plane canary
  #    (e.g. iter 1535) cannot win on "highest iteration."
  local preferred=""
  if preferred="$(pick_named_checkpoint "${KAGGLE_INPUT}" "${ZERO_PREFERRED_SEED}")"; then
    echo "${preferred}"
    return 0
  fi

  # 3) Highest weights_iter_XXXX.pt under /kaggle/input (prefer numbered over latest_)
  local best=""
  if best="$(pick_newest_iter_checkpoint "${KAGGLE_INPUT}")"; then
    echo "$best"
    return 0
  fi

  # 4) Fall back to latest_weights.pt (newest mtime if many)
  mapfile -t latests < <(find "${KAGGLE_INPUT}" -type f -name 'latest_weights.pt' 2>/dev/null | sort)
  if [[ ${#latests[@]} -eq 1 ]]; then
    echo "${latests[0]}"
    return 0
  fi
  if [[ ${#latests[@]} -gt 1 ]]; then
    local newest=""
    newest="$(ls -t "${latests[@]}" 2>/dev/null | head -n 1 || true)"
    if [[ -n "$newest" && -e "$newest" ]]; then
      echo "$newest"
      return 0
    fi
  fi
  return 1
}

RESUME_PATH=""
if RESUME_PATH="$(resolve_seed)"; then
  :
else
  RESUME_PATH=""
fi

echo "=== Tabula v4.1 launcher (gated curriculum, 13-plane eyes) ==="
echo "REPO_ROOT=${REPO_ROOT}"
echo "PYTHONPATH=${PYTHONPATH}"
echo "PYTHON_BIN=${PYTHON_BIN}"
echo "ZERO_OUTPUT_DIR=${ZERO_OUTPUT_DIR}"
echo "ZERO_SIMULATIONS=${ZERO_SIMULATIONS}"
echo "ZERO_GAMES=${ZERO_GAMES}"
echo "ZERO_TIME_LIMIT_HOURS=${ZERO_TIME_LIMIT_HOURS}"
echo "TABULA_REPETITION_PENALTY=${TABULA_REPETITION_PENALTY}"
echo "ZERO_PREFERRED_SEED=${ZERO_PREFERRED_SEED}"
echo "ZERO_RESUME_FROM=${RESUME_PATH:-<none>}"
echo "GATE unlock>=${ZERO_CURRICULUM_UNLOCK_UP}/20 x${ZERO_CURRICULUM_UNLOCK_STREAK} | drop<=${ZERO_CURRICULUM_DROP_DOWN}/20"

mkdir -p "${ZERO_OUTPUT_DIR}" "${ZERO_OUTPUT_DIR}/pgn_dumps"

HAS_LOCAL_CKPT=0
if compgen -G "${ZERO_OUTPUT_DIR}/weights_iter_*.pt" > /dev/null; then
  HAS_LOCAL_CKPT=1
fi

# Wipe replay only on a true v4.1 cold start (no local checkpoints yet).
if [[ "${HAS_LOCAL_CKPT}" -eq 0 ]]; then
  echo "Cold start: wiping replay/ for a clean v4.1 buffer."
  rm -rf "${ZERO_OUTPUT_DIR}/replay"
fi
mkdir -p "${ZERO_OUTPUT_DIR}/replay"

if [[ "${HAS_LOCAL_CKPT}" -eq 0 ]]; then
  if [[ -z "${RESUME_PATH}" || ! -e "${RESUME_PATH}" ]]; then
    echo "Seed checkpoint not found under ${KAGGLE_INPUT}." >&2
    echo "Mount the Run #2 output (${ZERO_PREFERRED_SEED}) or set ZERO_RESUME_FROM / ZERO_SEED_WEIGHTS." >&2
    echo "Do NOT seed from the Run #3 or Run #4 canary (20-plane / wiped mate skill)." >&2
    exit 2
  fi
  echo "Seeding from: ${RESUME_PATH}"
else
  echo "Resuming local v4.1 checkpoints in ${ZERO_OUTPUT_DIR} (seed ignored by pipeline)."
fi

RESUME_ARGS=()
if [[ "${HAS_LOCAL_CKPT}" -eq 0 && -n "${RESUME_PATH}" && -e "${RESUME_PATH}" ]]; then
  RESUME_ARGS=(--resume-from "${RESUME_PATH}")
fi

"${PYTHON_BIN}" -m tabula.pipeline \
  --no-tui \
  --output-dir "${ZERO_OUTPUT_DIR}" \
  "${RESUME_ARGS[@]}" \
  --time-limit-hours "${ZERO_TIME_LIMIT_HOURS}" \
  --games "${ZERO_GAMES}" \
  --simulations "${ZERO_SIMULATIONS}" \
  --arena-games "${ZERO_ARENA_GAMES:-0}" \
  --mate-exam-every "${ZERO_MATE_EXAM_EVERY:-50}" \
  --max-game-error-rate "${ZERO_MAX_GAME_ERROR_RATE:-0.20}" \
  --curriculum-gate \
  --curriculum-unlock-up "${ZERO_CURRICULUM_UNLOCK_UP}" \
  --curriculum-drop-down "${ZERO_CURRICULUM_DROP_DOWN}" \
  --curriculum-unlock-streak "${ZERO_CURRICULUM_UNLOCK_STREAK}"
