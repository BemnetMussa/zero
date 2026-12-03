#!/usr/bin/env bash
# Stage a script-based Kaggle kernel folder for the tiny baseline smoke.
# Does NOT push or run. Review, then: kaggle kernels push -p <folder> ...
#
# IMPORTANT: bundle the package under pkg/ (not src/). Kaggle script kernels
# use /kaggle/src for the entry script; a sibling folder named src/ collides.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
DEST="${REPO_ROOT}/kaggle/zero-baseline-smoke"

cd "${REPO_ROOT}"

if [[ ! -f "${DEST}/zero_baseline_smoke.py" || ! -f "${DEST}/kernel-metadata.json" ]]; then
  echo "pack: missing smoke templates under ${DEST}" >&2
  exit 1
fi

echo "Packing baseline package → ${DEST}/pkg/zero"
rm -rf "${DEST}/pkg" "${DEST}/src"
mkdir -p "${DEST}/pkg"
rsync -a --delete \
  --exclude '__pycache__/' \
  --exclude '*.pyc' \
  "${REPO_ROOT}/src/zero" "${DEST}/pkg/"

cp -f "${REPO_ROOT}/requirements.txt" "${DEST}/requirements-repo.txt"
cp -f "${REPO_ROOT}/pyproject.toml" "${DEST}/pyproject.toml"

python3 - <<PY
from pathlib import Path
root = Path("${DEST}")
assert (root / "zero_baseline_smoke.py").is_file()
assert (root / "kernel-metadata.json").is_file()
assert (root / "pkg/zero/pipeline.py").is_file()
text = (root / "pkg/zero/pipeline.py").read_text()
assert "--train-starts" in text
smoke = (root / "zero_baseline_smoke.py").read_text()
assert 'PKG = ROOT / "pkg"' in smoke
assert 'ROOT / "src"' not in smoke or "do NOT name" in smoke
print("bundle_ok:", root)
print("top-level:", sorted(p.name for p in root.iterdir()))
n_py = sum(1 for _ in (root / "pkg").rglob("*.py"))
print(f"bundled_py_files={n_py}")
PY

echo
echo "Ready to push:"
echo "  kaggle kernels push -p ${DEST} --accelerator NvidiaTeslaT4 -t 1800"
echo "Status / logs / download:"
echo "  kaggle kernels status bemnetmussa/zero-baseline-smoke"
echo "  kaggle kernels logs bemnetmussa/zero-baseline-smoke -f"
echo "  kaggle kernels output bemnetmussa/zero-baseline-smoke -p ./tmp_kaggle_baseline_smoke -o"
