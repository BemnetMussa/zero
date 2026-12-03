# Kaggle CLI kernels (Zero)

## `zero-baseline-smoke` — terminal workflow test only

Tiny remote GPU smoke: fresh init, standard starts, curriculum off, 1 game @ 8 sims, 4 optimizer updates, 2 arena games. **Not** Run #4 and **not** the full baseline cook.

Package code is bundled under `pkg/zero` (not `src/`) — Kaggle script kernels already use `/kaggle/src` for the entry script.

```bash
# 1) Stage bundled src/
./scripts/pack_kaggle_baseline_smoke.sh

# 2) Push + run on GPU (only when you confirm)
kaggle kernels push -p kaggle/zero-baseline-smoke --accelerator NvidiaTeslaT4 -t 1800

# 3) Monitor from the terminal
kaggle kernels status bemnetmussa/zero-baseline-smoke
kaggle kernels logs bemnetmussa/zero-baseline-smoke -f

# 4) Download output + checkpoint
mkdir -p tmp_kaggle_baseline_smoke
kaggle kernels output bemnetmussa/zero-baseline-smoke -p tmp_kaggle_baseline_smoke -o
```

Full baseline (later): `scripts/kaggle_baseline.sh` — separate kernel, locked knobs in the wiki.
