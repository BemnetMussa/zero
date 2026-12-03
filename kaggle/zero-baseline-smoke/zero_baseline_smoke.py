"""Tiny remote baseline smoke for Kaggle CLI workflow (NOT the full baseline cook).

Fresh init · standard chess starts · curriculum OFF · tiny sims/games/updates.
Writes smoke_report.json + a small checkpoint under /kaggle/working.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parent
# Kaggle script kernels place the entry script under /kaggle/src — do NOT name
# our bundle directory "src" or it collides with that runtime path.
PKG = ROOT / "pkg"  # contains zero/ package (PYTHONPATH=pkg)
OUT = Path("/kaggle/working/smoke_baseline")
REPORT = Path("/kaggle/working/smoke_report.json")

# Intentionally tiny — workflow proof only. Locked full-cook knobs stay in the wiki.
SMOKE = {
    "train_starts": "standard",
    "no_resume": True,
    "curriculum_gate": False,
    "mate_exam_every": 0,
    "iterations": 1,
    "games": 1,
    "simulations": 8,
    "checkpoint_every_updates": 4,
    "arena_games": 2,
    "arena_every": 1,
    "batch_size": 32,
    "epochs": 4,
    "keep_checkpoints": 3,
    "time_limit_hours": 0.25,
    "min_free_gb": 0.5,
}


def _run(cmd: list[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.check_call(cmd)


def _cuda_info() -> dict:
    import torch

    info = {
        "torch_version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "device_count": int(torch.cuda.device_count()) if torch.cuda.is_available() else 0,
        "device_name": None,
    }
    if info["cuda_available"]:
        info["device_name"] = torch.cuda.get_device_name(0)
    return info


def _resolve_pkg() -> Path:
    candidates = [
        PKG,
        ROOT / "pkg",
        Path("/kaggle/working/pkg"),
        Path("/kaggle/src/pkg"),
    ]
    for base in candidates:
        if (base / "zero" / "pipeline.py").is_file():
            return base
    search_roots = [ROOT, Path("/kaggle/working"), Path("/kaggle/src")]
    for search in search_roots:
        if not search.is_dir():
            continue
        for child in search.rglob("pipeline.py"):
            if child.parent.name == "zero":
                return child.parent.parent
    raise SystemExit(
        "Bundled pkg/zero missing. Run scripts/pack_kaggle_baseline_smoke.sh before push. "
        f"ROOT={ROOT} listing={sorted(p.name for p in ROOT.iterdir()) if ROOT.is_dir() else None}"
    )


def main() -> int:
    started = time.time()
    print("=== ZERO baseline smoke (CLI workflow test) ===", flush=True)
    print(f"ROOT={ROOT}", flush=True)
    print(f"__file__={Path(__file__).resolve()}", flush=True)
    if ROOT.is_dir():
        print(f"ROOT contents={sorted(p.name for p in ROOT.iterdir())}", flush=True)
    working = Path("/kaggle/working")
    if working.is_dir():
        print(f"working contents={sorted(p.name for p in working.iterdir())}", flush=True)

    pkg = _resolve_pkg()
    print(f"PKG={pkg}", flush=True)

    # Deps: Kaggle image has torch; ensure chess + numpy.
    req = ROOT / "requirements-smoke.txt"
    if not req.is_file():
        req = Path("/kaggle/working/requirements-smoke.txt")
    if not req.is_file():
        req = pkg.parent / "requirements-smoke.txt"
    _run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "-r",
            str(req),
        ]
    )

    os.environ["PYTHONPATH"] = f"{pkg}{os.pathsep}{os.environ.get('PYTHONPATH', '')}"
    sys.path.insert(0, str(pkg))

    cuda = _cuda_info()
    print(f"CUDA: {cuda}", flush=True)
    if not cuda["cuda_available"]:
        raise SystemExit("CUDA not available — refuse smoke (need remote GPU).")

    OUT.mkdir(parents=True, exist_ok=True)
    # Fresh smoke dir each run (do not continue prior smoke weights).
    for child in OUT.iterdir():
        if child.is_file():
            child.unlink()
        else:
            # leave nested dirs; pipeline will recreate as needed
            pass

    cmd = [
        sys.executable,
        "-m",
        "zero.pipeline",
        "--train-starts",
        "standard",
        "--no-resume",
        "--no-curriculum-gate",
        "--mate-exam-every",
        "0",
        "--iterations",
        str(SMOKE["iterations"]),
        "--games",
        str(SMOKE["games"]),
        "--simulations",
        str(SMOKE["simulations"]),
        "--checkpoint-every-updates",
        str(SMOKE["checkpoint_every_updates"]),
        "--arena-games",
        str(SMOKE["arena_games"]),
        "--arena-every",
        str(SMOKE["arena_every"]),
        "--batch-size",
        str(SMOKE["batch_size"]),
        "--epochs",
        str(SMOKE["epochs"]),
        "--keep-checkpoints",
        str(SMOKE["keep_checkpoints"]),
        "--time-limit-hours",
        str(SMOKE["time_limit_hours"]),
        "--min-free-gb",
        str(SMOKE["min_free_gb"]),
        "--output-dir",
        str(OUT),
        "--no-tui",
    ]
    print("pipeline cmd:", " ".join(cmd), flush=True)
    env = os.environ.copy()
    env.pop("ZERO_RESUME_FROM", None)
    env.pop("ZERO_SEED_WEIGHTS", None)
    rc = subprocess.call(cmd, env=env)
    elapsed = time.time() - started

    weights = sorted(OUT.glob("weights_iter_*.pt"))
    latest = OUT / "latest_weights.pt"
    champion = OUT / "champion_weights.pt"
    metrics = OUT / "metrics.jsonl"

    report = {
        "ok": rc == 0 and latest.is_file(),
        "exit_code": rc,
        "elapsed_seconds": round(elapsed, 1),
        "cuda": cuda,
        "smoke_config": SMOKE,
        "output_dir": str(OUT),
        "artifacts": {
            "latest_weights": latest.is_file(),
            "champion_weights": champion.is_file(),
            "weights_iter_count": len(weights),
            "weights_iter": [p.name for p in weights],
            "metrics_jsonl": metrics.is_file(),
        },
        "note": "workflow smoke only — not the full baseline experiment",
    }
    REPORT.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)

    # Convenience copies at /kaggle/working root for easy CLI download listing
    if latest.is_file():
        (Path("/kaggle/working") / "latest_weights.pt").write_bytes(latest.read_bytes())
    if REPORT.is_file():
        print(f"Wrote {REPORT}", flush=True)

    if not report["ok"]:
        raise SystemExit(f"smoke failed exit={rc} latest={latest.is_file()}")
    print("SMOKE_OK", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
