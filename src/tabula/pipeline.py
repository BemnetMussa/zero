"""Durable self-play and training pipeline for Tabula Zero."""

from __future__ import annotations

import argparse
import logging
import math
import os
import sys
import time
import traceback
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch

from tabula.evaluate.arena import Arena
from tabula.evaluate.mate_exam import run_mate_exam
from tabula.runtime import (
    RunPaths,
    WallClockBudget,
    atomic_jsonl_append,
    atomic_torch_save,
    check_disk_capacity,
    checkpoint_payload,
    load_checkpoint,
    peak_cuda_memory_mib,
    prune_run_artifacts,
    resolve_resume_checkpoint,
    utc_now,
)
from tabula.hardware.thermal import ThermalGuard
from tabula.selfplay.curriculum_gate import (
    DEFAULT_DROP_DOWN,
    DEFAULT_UNLOCK_STREAK,
    DEFAULT_UNLOCK_UP,
    CurriculumGate,
)
from tabula.selfplay.labels import repetition_penalty
from tabula.selfplay.worker import DEFAULT_RES_BLOCKS, DEFAULT_SIMULATIONS, SelfPlayWorker
from tabula.train.train import DEFAULT_EPOCHS, DEFAULT_MAX_FILES, TrainResult, train
from tabula.watch.live import LiveBoard

LOGGER = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
LEGACY_LATEST = PROJECT_ROOT / "models" / "tabula_v0.2_latest.pth"
LEGACY_CHAMPION = PROJECT_ROOT / "models" / "tabula_v0.2_champion.pth"
# Baseline cook: fixed optimizer-step window when --checkpoint-every-updates is unset.
DEFAULT_BASELINE_CHECKPOINT_UPDATES = 64


@dataclass
class SelfPlayStats:
    """Counters from one iteration's self-play phase."""

    games_requested: int
    games_attempted: int = 0
    games_completed: int = 0
    game_errors: int = 0
    full_board_games: int = 0
    cap_terminations: int = 0
    practice_games: int = 0
    practice_mates: int = 0
    stalled_rollouts_dropped: int = 0
    replay_examples: int = 0
    tier_counts: dict[int, int] | None = None

    def __post_init__(self) -> None:
        if self.tier_counts is None:
            self.tier_counts = {1: 0, 2: 0, 3: 0, 4: 0}

    @property
    def cap_termination_rate(self) -> float:
        if self.full_board_games == 0:
            return 0.0
        return self.cap_terminations / self.full_board_games


def _log_record(path: Path, event: str, **fields: Any) -> None:
    atomic_jsonl_append(path, {"event": event, "timestamp": utc_now(), **fields})


def _allowed_game_errors(games_requested: int, maximum_rate: float) -> int:
    """Allow the configured fraction, with one transient failure as a floor."""

    return max(1, math.floor(games_requested * maximum_rate))


def write_iteration_pgn(
    path: Path,
    mate_pgns: list[str],
    draw_pgns: list[str],
    *,
    max_draws: int = 5,
) -> Path:
    """Write all checkmates plus up to `max_draws` sample draws for the iteration."""

    path.parent.mkdir(parents=True, exist_ok=True)
    selected = list(mate_pgns) + list(draw_pgns[:max_draws])
    path.write_text("".join(selected), encoding="utf-8")
    return path


def run_selfplay_phase(
    worker: SelfPlayWorker,
    games: int,
    iteration: int,
    max_game_error_rate: float,
    metrics_path: Path,
    *,
    live: LiveBoard | None = None,
    thermal: ThermalGuard | None = None,
    curriculum_weights: dict[int, float] | None = None,
    train_starts: str = "curriculum",
) -> tuple[list[Any], SelfPlayStats, list[str], list[str]]:
    """Run self-play while tolerating a bounded number of game-level failures.

    Returns replay rows, stats, mate PGNs, and draw PGNs collected this iteration.
    Baseline (`train_starts="standard"`) ignores curriculum weights and always
    starts from the normal initial position.
    """

    if games <= 0:
        raise ValueError("games must be positive")
    if not 0.0 <= max_game_error_rate < 1.0:
        raise ValueError("max_game_error_rate must be in [0, 1)")
    if train_starts not in ("curriculum", "standard"):
        raise ValueError("train_starts must be 'curriculum' or 'standard'")

    all_data: list[Any] = []
    stats = SelfPlayStats(games_requested=games)
    allowed_errors = _allowed_game_errors(games, max_game_error_rate)
    mate_pgns: list[str] = []
    draw_pgns: list[str] = []
    worker.train_starts = train_starts
    play_weights = None if train_starts == "standard" else curriculum_weights
    if play_weights is not None:
        worker.curriculum_weights = play_weights

    for game_index in range(games):
        stats.games_attempted += 1

        try:
            if thermal is not None:
                thermal.check_and_cool()
            data = worker.play_game(
                live=live,
                weights=play_weights,
                train_starts=train_starts,
            )
        except Exception as exc:
            stats.game_errors += 1
            error_traceback = traceback.format_exc()
            LOGGER.warning(
                "Self-play game %d failed; dropping it and continuing:\n%s",
                game_index + 1,
                error_traceback,
            )
            _log_record(
                metrics_path,
                "game_error",
                iteration_idx=iteration,
                game_index=game_index + 1,
                error=repr(exc),
                traceback=error_traceback,
            )
            if stats.game_errors > allowed_errors:
                raise RuntimeError(
                    "Self-play error budget exceeded: "
                    f"{stats.game_errors} errors > {allowed_errors} allowed"
                ) from exc
            continue

        stats.games_completed += 1
        termination = worker.last_termination
        telemetry = getattr(worker, "last_telemetry", None) or {}
        tier = int(telemetry.get("tier", 4))
        stats.tier_counts[tier] = stats.tier_counts.get(tier, 0) + 1
        stats.practice_games += 1 if tier < 4 else 0
        if tier == 4:
            stats.full_board_games += 1
            if termination == "MOVE_LIMIT":
                stats.cap_terminations += 1
        if termination == "CHECKMATE":
            stats.practice_mates += 1
            pgn = getattr(worker, "last_pgn", None)
            if pgn:
                mate_pgns.append(pgn)
        else:
            pgn = getattr(worker, "last_pgn", None)
            if pgn:
                draw_pgns.append(pgn)

        all_data.extend(data)

    if stats.games_completed == 0:
        raise RuntimeError("All self-play games failed; no training data was produced")
    if stats.game_errors / games > max_game_error_rate:
        raise RuntimeError(
            "Self-play error rate exceeded: "
            f"{stats.game_errors}/{games} > {max_game_error_rate:.0%}"
        )
    if not all_data:
        raise RuntimeError("Self-play completed but produced no replay examples")

    stats.replay_examples = len(all_data)
    return all_data, stats, mate_pgns, draw_pgns


def _seed_weights(
    paths: RunPaths,
    checkpoint: dict[str, Any] | None,
    *,
    allow_legacy: bool = True,
) -> Path | None:
    """Resolve raw weights for self-play, reconstructing them from a checkpoint.

    Baseline cooks set `allow_legacy=False` so a leftover `models/tabula_v0.2_*.pth`
    cannot silently warm-start a fresh standard-start experiment.
    """

    if checkpoint is not None:
        # Raw files are derived artifacts. Rebuild them even when an older one
        # exists, because preemption may have landed after the canonical
        # versioned checkpoint but before its raw-weight mirrors.
        atomic_torch_save(checkpoint["model_state"], paths.latest_weights)
        if checkpoint.get("metadata", {}).get("metrics", {}).get("promoted"):
            atomic_torch_save(checkpoint["model_state"], paths.champion_weights)
        return paths.latest_weights
    candidates = [paths.latest_weights, paths.champion_weights]
    if allow_legacy:
        candidates.extend([LEGACY_LATEST, LEGACY_CHAMPION])
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def _iteration_metrics(
    iteration: int,
    stats: SelfPlayStats,
    result: TrainResult,
    duration_seconds: float,
    peak_cuda_mib: float,
    arena_metrics: dict[str, Any],
    *,
    cumulative_optimizer_steps: int = 0,
    wall_seconds_total: float = 0.0,
    train_starts: str = "curriculum",
) -> dict[str, Any]:
    return {
        "event": "iteration_complete",
        "timestamp": utc_now(),
        "iteration_idx": iteration,
        "policy_loss": result.policy_loss,
        "value_loss": result.value_loss,
        "total_loss": result.total_loss,
        "learning_rate": result.learning_rate,
        "optimizer_updates": result.optimizer_updates,
        "cumulative_optimizer_steps": cumulative_optimizer_steps,
        "wall_seconds_total": wall_seconds_total,
        "train_starts": train_starts,
        "cap_termination_rate": stats.cap_termination_rate,
        "games_completed": stats.games_completed,
        "games_attempted": stats.games_attempted,
        "game_errors": stats.game_errors,
        "stalled_rollouts_dropped": stats.stalled_rollouts_dropped,
        "replay_examples": stats.replay_examples,
        "peak_cuda_memory_mib": peak_cuda_mib,
        "iteration_seconds": duration_seconds,
        **arena_metrics,
    }


def _print_iteration_metrics(metrics: dict[str, Any]) -> None:
    print(
        "Iteration {iteration_idx} complete | policy_loss={policy_loss:.6f} "
        "value_loss={value_loss:.6f} total_loss={total_loss:.6f} | "
        "cap_termination_rate={cap_termination_rate:.3f} | games={games_completed}/"
        "{games_attempted} errors={game_errors} stalled_dropped={stalled_rollouts_dropped} | "
        "peak_cuda_memory={peak_cuda_memory_mib:.1f} MiB".format(**metrics)
    )
    if metrics["cap_termination_rate"] > 0.15:
        LOGGER.warning(
            "CAP TERMINATION TRIPWIRE: %.1f%% exceeds 15%%",
            metrics["cap_termination_rate"] * 100,
        )


def _storage_ready(
    paths: RunPaths,
    *,
    min_free_gb: float,
    keep_checkpoints: int,
    keep_replays: int,
) -> bool:
    ok, free_bytes, removed = check_disk_capacity(
        paths,
        min_free_bytes=int(min_free_gb * 1024**3),
        keep_checkpoints=keep_checkpoints,
        keep_replays=keep_replays,
    )
    removed_count = sum(len(items) for items in removed.values())
    if removed_count:
        print(
            f"Storage cleanup removed {len(removed['checkpoints'])} old checkpoints "
            f"and {len(removed['replays'])} old replay files."
        )
    free_gb = free_bytes / 1024**3
    if not ok:
        print(
            f"Graceful low-disk stop: {free_gb:.2f} GiB free is below "
            f"the {min_free_gb:.2f} GiB safety floor."
        )
    return ok


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run durable Tabula Zero training")
    parser.add_argument("--games", type=int, default=5, help="Self-play games per iteration")
    parser.add_argument(
        "--simulations",
        type=int,
        default=DEFAULT_SIMULATIONS,
        help="Full-search MCTS simulations per move",
    )
    parser.add_argument("--iterations", type=int, default=10000)
    parser.add_argument("--arena-games", type=int, default=0)
    parser.add_argument(
        "--arena-every",
        type=int,
        default=1,
        help=(
            "Run arena eval every N completed iterations when --arena-games > 0. "
            "Baseline cooks use a larger game count with arena-every > 1 so eval "
            "does not dominate the compute budget."
        ),
    )
    parser.add_argument("--mate-exam-every", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument(
        "--output-dir",
        default=os.environ.get("ZERO_OUTPUT_DIR", "./checkpoints"),
    )
    parser.add_argument("--time-limit-hours", type=float, default=7.5)
    parser.add_argument("--max-game-error-rate", type=float, default=0.20)
    parser.add_argument("--keep-checkpoints", type=int, default=3)
    parser.add_argument("--keep-replay-files", type=int, default=DEFAULT_MAX_FILES)
    parser.add_argument("--snapshot-every", type=int, default=25)
    parser.add_argument("--min-free-gb", type=float, default=2.0)
    parser.add_argument(
        "--train-starts",
        choices=("curriculum", "standard"),
        default="curriculum",
        help=(
            "curriculum (default): Run #4 piece-staircase starts. "
            "standard: baseline — 100%% normal initial position, no curriculum sampling."
        ),
    )
    parser.add_argument(
        "--checkpoint-every-updates",
        type=int,
        default=0,
        help=(
            "When >0, each train() call stops after this many optimizer steps "
            "(baseline fixed interval). 0 keeps the epoch-based curriculum schedule. "
            f"standard starts default to {DEFAULT_BASELINE_CHECKPOINT_UPDATES} if left 0."
        ),
    )
    parser.add_argument(
        "--curriculum-gate",
        dest="curriculum_gate",
        action="store_true",
        default=True,
        help="Run #4 bidirectional tier gate (default on)",
    )
    parser.add_argument(
        "--no-curriculum-gate",
        dest="curriculum_gate",
        action="store_false",
        help="Use the legacy flat 20/45/25/10 tier mix",
    )
    parser.add_argument(
        "--curriculum-unlock-up",
        type=int,
        default=int(os.environ.get("ZERO_CURRICULUM_UNLOCK_UP", DEFAULT_UNLOCK_UP)),
        help="Mate-exam mates/20 required to unlock the next tier",
    )
    parser.add_argument(
        "--curriculum-drop-down",
        type=int,
        default=int(os.environ.get("ZERO_CURRICULUM_DROP_DOWN", DEFAULT_DROP_DOWN)),
        help="Mate-exam mates/20 at or below which the gate drops a tier",
    )
    parser.add_argument(
        "--curriculum-unlock-streak",
        type=int,
        default=int(os.environ.get("ZERO_CURRICULUM_UNLOCK_STREAK", DEFAULT_UNLOCK_STREAK)),
        help="Consecutive exams at unlock-up before raising max tier",
    )
    parser.add_argument(
        "--resume-from",
        default=None,
        help="Checkpoint file or run directory to resume (defaults to newest in --output-dir)",
    )
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--no-tui", action="store_true")
    return parser.parse_args(argv)


def run(args: argparse.Namespace) -> int:
    """Execute the training loop. A failed iteration never replaces its predecessor."""

    if args.iterations <= 0:
        raise ValueError("iterations must be positive")
    if args.games <= 0:
        raise ValueError("games must be positive")
    if args.simulations <= 0:
        raise ValueError("simulations must be positive")
    if args.arena_games < 0:
        raise ValueError("arena_games cannot be negative")
    if args.arena_every < 1:
        raise ValueError("arena_every must be positive")
    if args.batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if args.epochs <= 0:
        raise ValueError("epochs must be positive")
    if args.mate_exam_every < 0:
        raise ValueError("mate_exam_every cannot be negative")
    if not 0.0 <= args.max_game_error_rate < 1.0:
        raise ValueError("max_game_error_rate must be in [0, 1)")
    if args.time_limit_hours <= 0:
        raise ValueError("time_limit_hours must be positive")
    if args.keep_checkpoints < 1:
        raise ValueError("keep_checkpoints must be positive")
    if args.keep_replay_files < 1:
        raise ValueError("keep_replay_files must be positive")
    if args.snapshot_every < 1:
        raise ValueError("snapshot_every must be positive")
    if args.min_free_gb < 0:
        raise ValueError("min_free_gb cannot be negative")
    if args.checkpoint_every_updates < 0:
        raise ValueError("checkpoint_every_updates cannot be negative")
    if args.curriculum_unlock_streak < 1:
        raise ValueError("curriculum_unlock_streak must be positive")
    if not 0 <= args.curriculum_drop_down < args.curriculum_unlock_up <= 20:
        raise ValueError(
            "need 0 <= curriculum_drop_down < curriculum_unlock_up <= 20"
        )
    is_baseline = args.train_starts == "standard"
    if is_baseline and args.resume_from:
        raise ValueError(
            "baseline (train-starts=standard) refuses --resume-from; "
            "use a fresh --output-dir and --no-resume (no Run #2 warm-start)"
        )
    if is_baseline and args.checkpoint_every_updates == 0:
        args.checkpoint_every_updates = DEFAULT_BASELINE_CHECKPOINT_UPDATES
    paths = RunPaths.from_value(args.output_dir)
    paths.ensure()
    if not _storage_ready(
        paths,
        min_free_gb=args.min_free_gb,
        keep_checkpoints=args.keep_checkpoints,
        keep_replays=args.keep_replay_files,
    ):
        return 0

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    checkpoint_path = resolve_resume_checkpoint(
        paths,
        resume_from=args.resume_from,
        no_resume=args.no_resume,
    )
    checkpoint = (
        load_checkpoint(checkpoint_path, map_location=device)
        if checkpoint_path is not None
        else None
    )
    iteration = int(checkpoint.get("iteration", 0)) + 1 if checkpoint else 1
    final_iteration = iteration + args.iterations - 1
    model_path = _seed_weights(paths, checkpoint, allow_legacy=not is_baseline)

    prior_gate = None
    if checkpoint is not None:
        prior_gate = (checkpoint.get("metadata") or {}).get("curriculum_gate")
    gate = CurriculumGate.from_state(
        prior_gate,
        enabled=bool(args.curriculum_gate) and not is_baseline,
        unlock_up=args.curriculum_unlock_up,
        drop_down=args.curriculum_drop_down,
        unlock_streak_needed=args.curriculum_unlock_streak,
    )

    thermal = ThermalGuard()
    budget = WallClockBudget(args.time_limit_hours)
    previous_iteration_seconds: float | None = None
    live = None if args.no_tui else LiveBoard()
    cumulative_optimizer_steps = 0
    if checkpoint is not None:
        cumulative_optimizer_steps = int(
            (checkpoint.get("metadata") or {}).get("cumulative_optimizer_steps", 0)
        )
    train_max_updates = (
        args.checkpoint_every_updates if args.checkpoint_every_updates > 0 else None
    )

    print(f"Device: {device}")
    print(f"Output: {paths.root}")
    print(f"MCTS simulations: {args.simulations}")
    print(f"Repetition penalty: {repetition_penalty():+.2f}")
    print(f"Train starts: {args.train_starts}")
    if train_max_updates is not None:
        print(f"Checkpoint every updates: {train_max_updates}")
    if is_baseline:
        print(
            "Baseline profile: standard starts | no curriculum sampling | "
            "no exam-driven tier updates | fresh init (no --resume-from)"
        )
    print(
        f"Curriculum gate: {'ON' if gate.enabled else 'OFF'} | "
        f"max_tier={gate.max_tier} | unlock>={gate.unlock_up}/20 "
        f"x{gate.unlock_streak_needed} | drop<={gate.drop_down}/20 | "
        f"weights={gate.weights()}"
    )
    if checkpoint_path is not None:
        print(
            f"Resuming from {checkpoint_path} at iteration {iteration} "
            f"(loaded model/optimizer/scheduler; replay dir preserved)"
        )

    try:
        while iteration <= final_iteration:
            if not _storage_ready(
                paths,
                min_free_gb=args.min_free_gb,
                keep_checkpoints=args.keep_checkpoints,
                keep_replays=args.keep_replay_files,
            ):
                return 0
            can_start, reason = budget.can_start_iteration(previous_iteration_seconds)
            if not can_start:
                message = f"Graceful stop before iteration {iteration}: {reason}"
                print(message)
                _log_record(
                    paths.metrics_path,
                    "time_budget_stop",
                    iteration_idx=iteration,
                    reason=reason,
                    elapsed_seconds=budget.elapsed_seconds,
                )
                return 0

            started = time.monotonic()
            candidate_path: Path | None = None
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats()

            try:
                if live is not None:
                    live.begin_round(iteration, model_path is not None)
                worker = SelfPlayWorker(
                    model_path=model_path,
                    num_simulations=args.simulations,
                    num_res_blocks=DEFAULT_RES_BLOCKS,
                )
                worker.train_starts = args.train_starts
                # Baseline ignores gate weights so self-play stays 100% standard start.
                curriculum_weights = None if is_baseline else gate.weights()
                replay, stats, mate_pgns, draw_pgns = run_selfplay_phase(
                    worker,
                    args.games,
                    iteration,
                    args.max_game_error_rate,
                    paths.metrics_path,
                    live=live,
                    thermal=thermal,
                    curriculum_weights=curriculum_weights,
                    train_starts=args.train_starts,
                )
                atomic_torch_save(replay, paths.replay_path(iteration))
                if args.mate_exam_every and iteration % args.mate_exam_every == 0:
                    write_iteration_pgn(
                        paths.pgn_path(iteration),
                        mate_pgns,
                        draw_pgns,
                        max_draws=5,
                    )
                    print(
                        f"PGN dump: {paths.pgn_path(iteration)} "
                        f"({len(mate_pgns)} mates, {min(5, len(draw_pgns))} draws)"
                    )

                result = train(
                    data_dir=paths.replay_dir,
                    model_path=model_path,
                    checkpoint=checkpoint,
                    batch_size=args.batch_size,
                    epochs=args.epochs,
                    device=device,
                    live=live,
                    max_updates=train_max_updates,
                )
                cumulative_optimizer_steps += int(result.optimizer_updates)

                candidate_path = paths.root / f".candidate_iter_{iteration:04d}.pt"
                atomic_torch_save(result.model.state_dict(), candidate_path)
                gate_event: dict[str, Any] | None = None
                if args.mate_exam_every and iteration % args.mate_exam_every == 0:
                    exam_summary = run_mate_exam(
                        str(candidate_path),
                        num_simulations=args.simulations,
                        out_path=str(paths.root / f"mate_exam_iter_{iteration:04d}.json"),
                    )
                    # Baseline: exam may log offline, but never steers tier mix.
                    if not is_baseline:
                        gate_event = gate.update_from_exam(
                            exam_summary["mates"],
                            exam_summary["n"],
                        )
                        gate_event["iteration_idx"] = iteration
                        _log_record(
                            paths.metrics_path,
                            gate_event["event"],
                            **{k: v for k, v in gate_event.items() if k != "event"},
                        )
                        print(
                            f"Curriculum gate: exam {exam_summary['mates']}/"
                            f"{exam_summary['n']} → {gate_event['action']} | "
                            f"max_tier {gate_event['max_tier_before']}→"
                            f"{gate_event['max_tier_after']} | "
                            f"weights={gate.weights()}"
                        )
                    else:
                        _log_record(
                            paths.metrics_path,
                            "mate_exam_offline",
                            iteration_idx=iteration,
                            mates=exam_summary["mates"],
                            n=exam_summary["n"],
                            train_starts=args.train_starts,
                        )
                        print(
                            f"Baseline mate exam (offline, no gate update): "
                            f"{exam_summary['mates']}/{exam_summary['n']}"
                        )
                promoted = not paths.champion_weights.exists()
                arena_metrics: dict[str, Any] = {
                    "arena_games": 0,
                    "arena_wins": 0,
                    "arena_losses": 0,
                    "arena_draws": 0,
                    "arena_win_rate": None,
                    "score_rate": None,
                    "promoted": promoted,
                }
                run_arena = (
                    args.arena_games > 0
                    and paths.champion_weights.exists()
                    and iteration % args.arena_every == 0
                )
                if run_arena:
                    arena = Arena(
                        champion_path=paths.champion_weights,
                        challenger_path=candidate_path,
                        num_simulations=args.simulations,
                    )
                    promoted = arena.evaluate(
                        num_games=args.arena_games,
                        live=live,
                        promote=False,
                    )
                    score_rate = arena.last_win_rate
                    arena_metrics = {
                        "arena_games": arena.last_games,
                        "arena_wins": arena.last_wins,
                        "arena_losses": arena.last_losses,
                        "arena_draws": arena.last_draws,
                        "arena_win_rate": score_rate,
                        "score_rate": score_rate,
                        "promoted": promoted,
                    }
                    _log_record(
                        paths.metrics_path,
                        "baseline_eval" if is_baseline else "arena_eval",
                        iteration_idx=iteration,
                        cumulative_optimizer_steps=cumulative_optimizer_steps,
                        wall_seconds_total=budget.elapsed_seconds,
                        games=arena.last_games,
                        wins=arena.last_wins,
                        draws=arena.last_draws,
                        losses=arena.last_losses,
                        score_rate=score_rate,
                        simulations=args.simulations,
                        peak_cuda_memory_mib=peak_cuda_memory_mib(device),
                    )
                    if live is not None:
                        live.note_match(
                            arena.last_win_rate,
                            arena.last_games,
                            promoted,
                            ch_wins=arena.last_wins,
                            ch_losses=arena.last_losses,
                            draws=arena.last_draws,
                        )
                elif live is not None and promoted:
                    live.note_match(1.0, 0, True, first=True)

                duration = time.monotonic() - started
                peak_memory = peak_cuda_memory_mib(device)
                metrics = _iteration_metrics(
                    iteration,
                    stats,
                    result,
                    duration,
                    peak_memory,
                    arena_metrics,
                    cumulative_optimizer_steps=cumulative_optimizer_steps,
                    wall_seconds_total=budget.elapsed_seconds,
                    train_starts=args.train_starts,
                )
                metrics["curriculum_max_tier"] = gate.max_tier
                metrics["curriculum_weights"] = (
                    None if is_baseline else gate.weights()
                )
                if gate_event is not None:
                    metrics["curriculum_gate_action"] = gate_event["action"]
                payload = checkpoint_payload(
                    iteration=iteration,
                    model_state=result.model.state_dict(),
                    optimizer_state=result.optimizer.state_dict(),
                    scheduler_state=result.scheduler.state_dict(),
                    metadata={
                        "metrics": metrics,
                        "config": vars(args),
                        "selfplay": asdict(stats),
                        "repetition_penalty": repetition_penalty(),
                        "curriculum_gate": gate.to_state(),
                        "cumulative_optimizer_steps": cumulative_optimizer_steps,
                        "train_starts": args.train_starts,
                    },
                )

                # The versioned checkpoint is canonical and written first. Raw
                # weights are reconstructable from it if preemption lands between files.
                atomic_torch_save(payload, paths.checkpoint_path(iteration))
                atomic_torch_save(result.model.state_dict(), paths.latest_weights)
                if promoted:
                    atomic_torch_save(result.model.state_dict(), paths.champion_weights)
                if iteration % args.snapshot_every == 0:
                    atomic_torch_save(
                        result.model.state_dict(),
                        paths.snapshot_path(iteration),
                    )
                atomic_jsonl_append(paths.metrics_path, metrics)
                candidate_path.unlink(missing_ok=True)
                removed = prune_run_artifacts(
                    paths,
                    keep_checkpoints=args.keep_checkpoints,
                    keep_replays=args.keep_replay_files,
                )
                if removed["checkpoints"] or removed["replays"]:
                    print(
                        f"Retention: kept {args.keep_checkpoints} checkpoints and "
                        f"{args.keep_replay_files} replay files."
                    )

                _print_iteration_metrics(metrics)
                checkpoint = payload
                model_path = paths.latest_weights
                previous_iteration_seconds = duration
                iteration += 1
                # Drop the per-iteration self-play worker graph, then release
                # cached CUDA blocks so VRAM does not creep across 150+ iters.
                del worker, result, replay
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            except Exception as exc:
                if candidate_path is not None:
                    candidate_path.unlink(missing_ok=True)
                error_traceback = traceback.format_exc()
                LOGGER.error(
                    "Iteration %d failed; the previous checkpoint remains intact:\n%s",
                    iteration,
                    error_traceback,
                )
                _log_record(
                    paths.metrics_path,
                    "iteration_error",
                    iteration_idx=iteration,
                    error=repr(exc),
                    traceback=error_traceback,
                )
                raise
    except KeyboardInterrupt:
        print("Stopped by user; the last complete checkpoint remains intact.")
        return 0
    finally:
        if live is not None and live.tui is not None:
            live.tui.close()

    return 0


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    return run(parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
