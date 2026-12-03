#!/usr/bin/env python3
"""Focused baseline validation: 3×64 update windows, frozen arena opponent checks.

Does NOT launch the 24h experiment. Writes a report under the output dir.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
import time
from pathlib import Path

import chess
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from zero import pipeline  # noqa: E402
from zero.evaluate import arena as arena_mod  # noqa: E402
from zero.runtime import RunPaths, load_checkpoint  # noqa: E402


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    out = Path(
        sys.argv[1]
        if len(sys.argv) > 1
        else ROOT / f"tmp_baseline_validate_{time.strftime('%Y%m%d_%H%M%S')}"
    )
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / "validate.log"
    report_path = out / "validate_report.json"

    champion_events: list[dict] = []
    OriginalArena = arena_mod.Arena

    class InstrumentedArena(OriginalArena):
        def evaluate(self, *args, **kwargs):
            path = Path(self.champion_path)
            before = _sha256(path) if path.exists() else None
            mtime_before = path.stat().st_mtime if path.exists() else None
            promote = kwargs.get("promote", True)
            result = super().evaluate(*args, **kwargs)
            after = _sha256(path) if path.exists() else None
            mtime_after = path.stat().st_mtime if path.exists() else None
            champion_events.append(
                {
                    "event": "arena_evaluate",
                    "promote_flag": promote,
                    "sha_before": before,
                    "sha_after": after,
                    "mtime_before": mtime_before,
                    "mtime_after": mtime_after,
                    "unchanged_during_eval": before == after,
                    "returned_promoted": bool(result),
                }
            )
            return result

    args = pipeline.parse_args(
        [
            "--train-starts",
            "standard",
            "--no-resume",
            "--no-curriculum-gate",
            "--mate-exam-every",
            "0",
            "--checkpoint-every-updates",
            "64",
            "--iterations",
            "3",
            "--games",
            "1",
            "--simulations",
            "8",
            "--arena-games",
            "4",
            "--arena-every",
            "2",
            "--keep-checkpoints",
            "10",
            "--batch-size",
            "32",
            "--epochs",
            "40",
            "--time-limit-hours",
            "2",
            "--min-free-gb",
            "1.0",
            "--output-dir",
            str(out),
            "--no-tui",
        ]
    )

    started = time.monotonic()
    with log_path.open("w", encoding="utf-8") as log_f:
        class Tee:
            def write(self, s: str) -> int:
                log_f.write(s)
                log_f.flush()
                sys.__stdout__.write(s)
                return len(s)

            def flush(self) -> None:
                log_f.flush()
                sys.__stdout__.flush()

        old_out, old_err = sys.stdout, sys.stderr
        sys.stdout = Tee()  # type: ignore[assignment]
        sys.stderr = Tee()  # type: ignore[assignment]
        try:
            arena_mod.Arena = InstrumentedArena  # type: ignore[misc]
            pipeline.Arena = InstrumentedArena  # type: ignore[misc]
            rc = pipeline.run(args)
        finally:
            arena_mod.Arena = OriginalArena  # type: ignore[misc]
            pipeline.Arena = OriginalArena  # type: ignore[misc]
            sys.stdout, sys.stderr = old_out, old_err

    elapsed = time.monotonic() - started
    text = log_path.read_text(encoding="utf-8")
    start_fen = chess.STARTING_FEN
    fen_matches = re.findall(
        r"Starting Tier (\d+) game .* from ([^\n]+)", text
    )
    all_standard = bool(fen_matches) and all(
        tier == "4" and fen.strip() == start_fen for tier, fen in fen_matches
    )

    rows = [
        json.loads(line)
        for line in (out / "metrics.jsonl").read_text().splitlines()
        if line.strip()
    ]
    completes = [r for r in rows if r.get("event") == "iteration_complete"]
    evals = [r for r in rows if r.get("event") == "baseline_eval"]

    update_ok = all(int(r.get("optimizer_updates", -1)) == 64 for r in completes)
    cum_ok = [int(r["cumulative_optimizer_steps"]) for r in completes] == [
        64 * (i + 1) for i in range(len(completes))
    ]
    starts_ok = all(r.get("train_starts") == "standard" for r in completes)
    weights_null = all(r.get("curriculum_weights") is None for r in completes)
    no_gate_events = not any(
        r.get("event") in ("curriculum_gate", "mate_exam")
        or str(r.get("event", "")).startswith("curriculum_gate")
        for r in rows
    )
    no_exam_offline_steering = not any(
        r.get("event") == "mate_exam_offline" for r in rows
    )  # mate-exam-every=0

    ckpt_meta = []
    for ck in sorted(out.glob("weights_iter_*.pt")):
        obj = load_checkpoint(ck, map_location="cpu")
        meta = obj.get("metadata") or {}
        sp = meta.get("selfplay") or {}
        ckpt_meta.append(
            {
                "file": ck.name,
                "iteration": obj.get("iteration"),
                "cumulative_optimizer_steps": meta.get("cumulative_optimizer_steps"),
                "train_starts": meta.get("train_starts"),
                "tier_counts": sp.get("tier_counts"),
            }
        )

    # Champion cadence: with arena-every=2, arena only on iteration 2 among 1..3.
    eval_iters = [r.get("iteration_idx") for r in evals]
    arena_cadence_ok = eval_iters == [2]

    # Freeze during eval: instrumented events
    freeze_ok = bool(champion_events) and all(
        e.get("unchanged_during_eval") and e.get("promote_flag") is False
        for e in champion_events
    )

    # After iter 1 champion exists; hash at end of each iter from file history via checkpoints' promoted flag
    champion_path = RunPaths.from_value(out).champion_weights
    champion_exists = champion_path.exists()

    report = {
        "output_dir": str(out),
        "runtime_seconds": round(elapsed, 2),
        "pipeline_return_code": rc,
        "windows": len(completes),
        "checks": {
            "exactly_64_updates_per_window": update_ok,
            "cumulative_steps_64_128_192": cum_ok,
            "all_games_starting_fen": all_standard,
            "train_starts_standard": starts_ok,
            "curriculum_weights_null": weights_null,
            "no_exam_gate_steering_events": no_gate_events and no_exam_offline_steering,
            "arena_only_on_intended_checkpoint": arena_cadence_ok,
            "champion_frozen_during_evaluate": freeze_ok,
            "champion_file_exists": champion_exists,
        },
        "fen_starts": [{"tier": t, "fen": f.strip()} for t, f in fen_matches],
        "iteration_complete": [
            {
                "iteration_idx": r.get("iteration_idx"),
                "optimizer_updates": r.get("optimizer_updates"),
                "cumulative_optimizer_steps": r.get("cumulative_optimizer_steps"),
                "train_starts": r.get("train_starts"),
                "curriculum_weights": r.get("curriculum_weights"),
                "arena_games": r.get("arena_games"),
                "score_rate": r.get("score_rate"),
                "promoted": r.get("promoted"),
            }
            for r in completes
        ],
        "baseline_eval": evals,
        "champion_events": champion_events,
        "checkpoints": ckpt_meta,
        "log_excerpts": {
            "train_starts_line": next(
                (ln for ln in text.splitlines() if ln.startswith("Train starts:")),
                None,
            ),
            "baseline_profile_line": next(
                (ln for ln in text.splitlines() if ln.startswith("Baseline profile:")),
                None,
            ),
            "curriculum_gate_line": next(
                (ln for ln in text.splitlines() if ln.startswith("Curriculum gate:")),
                None,
            ),
        },
    }
    report["all_passed"] = all(report["checks"].values()) and rc == 0
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== BASELINE VALIDATE REPORT ===")
    print(json.dumps(report["checks"], indent=2))
    print(f"runtime_seconds={report['runtime_seconds']}")
    print(f"all_passed={report['all_passed']}")
    print(f"report={report_path}")
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
