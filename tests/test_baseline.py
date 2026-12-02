"""Baseline profile tests — curriculum-free self-play cook."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import chess
import torch

from tabula import pipeline
from tabula.mcts.search import Node
from tabula.runtime import RunPaths, load_checkpoint
from tabula.selfplay import worker as worker_module
from tabula.selfplay.worker import SelfPlayWorker
from tabula.train.train import TrainResult, train as real_train
from tabula.game.action_encoder import ActionEncoder
from tabula.game.encoder import INPUT_PLANES


class FakeState:
    def __init__(self, state):
        self._state = state

    def state_dict(self):
        return self._state


class FakeWorker:
    """Pipeline stub that records play_game kwargs."""

    outcomes = []
    last_kwargs = None

    def __init__(self, **_kwargs):
        self._outcomes = list(type(self).outcomes)
        self.last_termination = None
        self.last_telemetry = None
        self.last_pgn = None
        self.train_starts = "curriculum"
        self.curriculum_weights = None

    def play_game(self, **kwargs):
        type(self).last_kwargs = kwargs
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        data, self.last_termination, tier = outcome
        train_starts = kwargs.get("train_starts", self.train_starts)
        if train_starts == "standard":
            tier = 4
            start_fen = chess.Board().fen()
        else:
            start_fen = "curriculum"
        self.last_telemetry = {
            "tier": tier,
            "train_starts": train_starts,
            "start_fen": start_fen,
        }
        self.last_pgn = f'[Event "tier{tier}"]\n\n*\n'
        return data


def _train_result(updates: int = 1) -> TrainResult:
    return TrainResult(
        model=FakeState({"weight": torch.tensor([1.0])}),
        optimizer=FakeState({"step": updates}),
        scheduler=FakeState({"cycle": 1}),
        policy_loss=1.0,
        value_loss=0.2,
        total_loss=1.2,
        learning_rate=0.001,
        examples=1,
        optimizer_updates=updates,
    )


def _baseline_args(tmp: str, **extra: str) -> list[str]:
    args = [
        "--no-tui",
        "--output-dir",
        tmp,
        "--train-starts",
        "standard",
        "--no-resume",
        "--mate-exam-every",
        "0",
        "--iterations",
        "1",
        "--games",
        "1",
        "--time-limit-hours",
        "1",
        "--checkpoint-every-updates",
        "4",
    ]
    for key, value in extra.items():
        args.extend([f"--{key.replace('_', '-')}", value])
    return args


class StandardStartTests(unittest.TestCase):
    def test_standard_start_uses_initial_fen(self) -> None:
        class FakeMCTS:
            def __init__(self):
                self.num_simulations = 1

            def predict(self, _board, _encoder):
                return {}, 0.0

            def search(self, position, _encoder, **_kwargs):
                move = next(iter(position.legal_moves))
                child = Node(0.5)
                child.visit_count = 1
                root = Node(1.0)
                root.children = {move: child}
                child.parent = root
                root.visit_count = 1
                return root

        worker = object.__new__(SelfPlayWorker)
        worker.mcts = FakeMCTS()
        worker.action_encoder = ActionEncoder()
        worker.last_termination = None
        worker.last_root_noise_calls = 0
        worker.last_telemetry = None
        worker.last_pgn = None
        worker.last_tier = None
        worker.curriculum_weights = {"1": 1.0}
        worker.train_starts = "standard"

        with (
            mock.patch.object(worker_module, "advance_root", return_value=None),
            mock.patch.object(
                worker_module,
                "MAX_PLIES",
                1,
            ),
        ):
            worker.play_game(train_starts="standard")

        expected = chess.Board().fen()
        self.assertEqual(worker.last_telemetry["start_fen"], expected)
        self.assertEqual(worker.last_telemetry["tier"], 4)
        self.assertEqual(worker.last_telemetry["train_starts"], "standard")
        self.assertEqual(worker.last_tier, 4)

    def test_standard_start_never_calls_sample_curriculum_board(self) -> None:
        class FakeMCTS:
            def __init__(self):
                self.num_simulations = 1

            def predict(self, _board, _encoder):
                return {}, 0.0

            def search(self, position, _encoder, **_kwargs):
                move = next(iter(position.legal_moves))
                child = Node(0.5)
                child.visit_count = 1
                root = Node(1.0)
                root.children = {move: child}
                child.parent = root
                root.visit_count = 1
                return root

        worker = object.__new__(SelfPlayWorker)
        worker.mcts = FakeMCTS()
        worker.action_encoder = ActionEncoder()
        worker.last_termination = None
        worker.last_root_noise_calls = 0
        worker.last_telemetry = None
        worker.last_pgn = None
        worker.last_tier = None
        worker.curriculum_weights = None
        worker.train_starts = "standard"

        def boom(*_a, **_k):
            raise AssertionError("sample_curriculum_board must not run in standard mode")

        with (
            mock.patch.object(worker_module, "sample_curriculum_board", side_effect=boom),
            mock.patch.object(worker_module, "advance_root", return_value=None),
            mock.patch.object(worker_module, "MAX_PLIES", 1),
        ):
            worker.play_game(train_starts="standard")

        self.assertEqual(worker.last_telemetry["train_starts"], "standard")

    def test_curriculum_mode_still_samples(self) -> None:
        called = {"n": 0}

        class FakeMCTS:
            def __init__(self):
                self.num_simulations = 1

            def predict(self, _board, _encoder):
                return {}, 0.0

            def search(self, position, _encoder, **_kwargs):
                move = next(iter(position.legal_moves))
                child = Node(0.5)
                child.visit_count = 1
                root = Node(1.0)
                root.children = {move: child}
                child.parent = root
                root.visit_count = 1
                return root

        worker = object.__new__(SelfPlayWorker)
        worker.mcts = FakeMCTS()
        worker.action_encoder = ActionEncoder()
        worker.last_termination = None
        worker.last_root_noise_calls = 0
        worker.last_telemetry = None
        worker.last_pgn = None
        worker.last_tier = None
        worker.curriculum_weights = None
        worker.train_starts = "curriculum"

        board = chess.Board("8/8/8/8/8/2k5/5q2/K7 b - - 0 1")
        from tabula.selfplay.practice import CurriculumStart

        fake_start = CurriculumStart(board=board, tier=1, piece_count=3)

        def sampler(*_a, **_k):
            called["n"] += 1
            return fake_start

        with (
            mock.patch.object(worker_module, "sample_curriculum_board", side_effect=sampler),
            mock.patch.object(worker_module, "advance_root", return_value=None),
            mock.patch.object(worker_module, "MAX_PLIES", 1),
        ):
            worker.play_game(train_starts="curriculum")

        self.assertEqual(called["n"], 1)
        self.assertEqual(worker.last_telemetry["tier"], 1)


class BaselineGateTests(unittest.TestCase):
    def test_baseline_mate_exam_does_not_call_update_from_exam(self) -> None:
        FakeWorker.outcomes = [([("s", "p", "z", 1.0)], "CHECKMATE", 4)]
        with tempfile.TemporaryDirectory() as tmp:
            args = pipeline.parse_args(
                _baseline_args(tmp, mate_exam_every="1")
            )
            with (
                mock.patch.object(pipeline, "SelfPlayWorker", FakeWorker),
                mock.patch.object(pipeline, "train", return_value=_train_result(4)),
                mock.patch.object(
                    pipeline,
                    "run_mate_exam",
                    return_value={"mates": 18, "n": 20},
                ),
                mock.patch.object(
                    pipeline.CurriculumGate,
                    "update_from_exam",
                    side_effect=AssertionError("gate must not update in baseline"),
                ) as update_mock,
                mock.patch.object(pipeline.torch.cuda, "is_available", return_value=False),
                mock.patch.object(pipeline, "ThermalGuard"),
            ):
                self.assertEqual(pipeline.run(args), 0)
            update_mock.assert_not_called()
            records = [
                json.loads(line)
                for line in RunPaths.from_value(tmp).metrics_path.read_text().splitlines()
            ]
            self.assertTrue(any(r.get("event") == "mate_exam_offline" for r in records))

    def test_baseline_ignores_gate_weights_for_selfplay(self) -> None:
        FakeWorker.outcomes = [([("s", "p", "z", 1.0)], "CHECKMATE", 1)]
        FakeWorker.last_kwargs = None
        with tempfile.TemporaryDirectory() as tmp:
            args = pipeline.parse_args(_baseline_args(tmp))
            with (
                mock.patch.object(pipeline, "SelfPlayWorker", FakeWorker),
                mock.patch.object(pipeline, "train", return_value=_train_result(4)),
                mock.patch.object(pipeline.torch.cuda, "is_available", return_value=False),
                mock.patch.object(pipeline, "ThermalGuard"),
            ):
                self.assertEqual(pipeline.run(args), 0)
        self.assertIsNotNone(FakeWorker.last_kwargs)
        self.assertEqual(FakeWorker.last_kwargs.get("train_starts"), "standard")
        self.assertIsNone(FakeWorker.last_kwargs.get("weights"))


class BaselineFreshInitTests(unittest.TestCase):
    def test_baseline_refuses_resume_from_seed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            seed = Path(tmp) / "seed.pt"
            torch.save({"model_state": {"w": 1}}, seed)
            args = pipeline.parse_args(
                [
                    "--no-tui",
                    "--train-starts",
                    "standard",
                    "--resume-from",
                    str(seed),
                    "--output-dir",
                    tmp,
                    "--iterations",
                    "1",
                    "--games",
                    "1",
                    "--mate-exam-every",
                    "0",
                    "--time-limit-hours",
                    "1",
                ]
            )
            with self.assertRaises(ValueError) as raised:
                pipeline.run(args)
            self.assertIn("refuses --resume-from", str(raised.exception))

    def test_baseline_no_resume_empty_dir_passes_none_checkpoint(self) -> None:
        FakeWorker.outcomes = [([("s", "p", "z", 1.0)], "CHECKMATE", 4)]
        with tempfile.TemporaryDirectory() as tmp:
            args = pipeline.parse_args(_baseline_args(tmp))
            with (
                mock.patch.object(pipeline, "SelfPlayWorker", FakeWorker),
                mock.patch.object(
                    pipeline, "train", return_value=_train_result(4)
                ) as train_mock,
                mock.patch.object(pipeline.torch.cuda, "is_available", return_value=False),
                mock.patch.object(pipeline, "ThermalGuard"),
            ):
                self.assertEqual(pipeline.run(args), 0)
            self.assertIsNone(train_mock.call_args.kwargs.get("checkpoint"))


class BaselineOptimizerCheckpointTests(unittest.TestCase):
    def test_train_counts_optimizer_updates(self) -> None:
        import numpy as np

        pi = np.zeros(4672, dtype=np.float32)
        z = np.array([0.0], dtype=np.float32)
        w = np.array([1.0], dtype=np.float32)
        rows = [
            (np.zeros((INPUT_PLANES, 8, 8), dtype=np.float32), pi, z, w)
            for _ in range(4)
        ]
        with tempfile.TemporaryDirectory() as tmp:
            torch.save(rows, Path(tmp) / "replay.pt")
            result = real_train(
                data_dir=tmp,
                batch_size=2,
                epochs=5,
                device="cpu",
                max_updates=3,
            )
        self.assertEqual(result.optimizer_updates, 3)

    def test_train_max_updates_ignores_short_epoch_budget(self) -> None:
        """Smoke bug: 3 batches/epoch × 20 epochs stopped at 60 < 64."""
        import numpy as np

        pi = np.zeros(4672, dtype=np.float32)
        z = np.array([0.0], dtype=np.float32)
        w = np.array([1.0], dtype=np.float32)
        rows = [
            (np.zeros((INPUT_PLANES, 8, 8), dtype=np.float32), pi, z, w)
            for _ in range(4)
        ]
        with tempfile.TemporaryDirectory() as tmp:
            torch.save(rows, Path(tmp) / "replay.pt")
            result = real_train(
                data_dir=tmp,
                batch_size=2,
                epochs=1,  # would only allow 2 updates if epochs capped the window
                device="cpu",
                max_updates=5,
            )
        self.assertEqual(result.optimizer_updates, 5)

    def test_baseline_checkpoint_every_n_updates(self) -> None:
        FakeWorker.outcomes = [
            ([("s", "p", "z", 1.0)], "CHECKMATE", 4),
            ([("s", "p", "z", 1.0)], "CHECKMATE", 4),
        ]

        def train_side_effect(**kwargs):
            self.assertEqual(kwargs.get("max_updates"), 4)
            return _train_result(4)

        with tempfile.TemporaryDirectory() as tmp:
            args = pipeline.parse_args(
                [
                    "--no-tui",
                    "--output-dir",
                    tmp,
                    "--train-starts",
                    "standard",
                    "--no-resume",
                    "--mate-exam-every",
                    "0",
                    "--iterations",
                    "2",
                    "--games",
                    "1",
                    "--time-limit-hours",
                    "1",
                    "--checkpoint-every-updates",
                    "4",
                    "--keep-checkpoints",
                    "5",
                ]
            )
            with (
                mock.patch.object(pipeline, "SelfPlayWorker", FakeWorker),
                mock.patch.object(pipeline, "train", side_effect=train_side_effect),
                mock.patch.object(pipeline.torch.cuda, "is_available", return_value=False),
                mock.patch.object(pipeline, "ThermalGuard"),
            ):
                self.assertEqual(pipeline.run(args), 0)

            paths = RunPaths.from_value(tmp)
            ckpt1 = load_checkpoint(paths.checkpoint_path(1))
            ckpt2 = load_checkpoint(paths.checkpoint_path(2))
            self.assertEqual(ckpt1["metadata"]["cumulative_optimizer_steps"], 4)
            self.assertEqual(ckpt2["metadata"]["cumulative_optimizer_steps"], 8)

    def test_latest_weights_is_training_model(self) -> None:
        FakeWorker.outcomes = [
            ([("s", "p", "z", 1.0)], "CHECKMATE", 4),
            ([("s", "p", "z", 1.0)], "CHECKMATE", 4),
        ]
        model_paths: list = []

        def capture_worker(**kwargs):
            model_paths.append(kwargs.get("model_path"))
            return FakeWorker()

        with tempfile.TemporaryDirectory() as tmp:
            args = pipeline.parse_args(
                [
                    "--no-tui",
                    "--output-dir",
                    tmp,
                    "--train-starts",
                    "standard",
                    "--no-resume",
                    "--mate-exam-every",
                    "0",
                    "--iterations",
                    "2",
                    "--games",
                    "1",
                    "--time-limit-hours",
                    "1",
                    "--checkpoint-every-updates",
                    "4",
                ]
            )
            with (
                mock.patch.object(pipeline, "SelfPlayWorker", side_effect=capture_worker),
                mock.patch.object(pipeline, "train", return_value=_train_result(4)),
                mock.patch.object(pipeline.torch.cuda, "is_available", return_value=False),
                mock.patch.object(pipeline, "ThermalGuard"),
            ):
                self.assertEqual(pipeline.run(args), 0)

            paths = RunPaths.from_value(tmp)
            self.assertEqual(model_paths[0], None)
            self.assertEqual(model_paths[1], paths.latest_weights)
            self.assertTrue(paths.latest_weights.exists())


class BaselineEvalTests(unittest.TestCase):
    def test_arena_receives_pipeline_simulations(self) -> None:
        FakeWorker.outcomes = [([("s", "p", "z", 1.0)], "CHECKMATE", 4)]
        with tempfile.TemporaryDirectory() as tmp:
            paths = RunPaths.from_value(tmp)
            paths.ensure()
            torch.save({"w": 0}, paths.champion_weights)
            args = pipeline.parse_args(
                _baseline_args(tmp, arena_games="2", simulations="77")
            )
            captured = {}

            class FakeArena:
                def __init__(self, **kwargs):
                    captured.update(kwargs)
                    self.last_games = 2
                    self.last_wins = 1
                    self.last_losses = 0
                    self.last_draws = 1
                    self.last_win_rate = 0.75

                def evaluate(self, **_kwargs):
                    return False

            with (
                mock.patch.object(pipeline, "SelfPlayWorker", FakeWorker),
                mock.patch.object(pipeline, "train", return_value=_train_result(4)),
                mock.patch.object(pipeline, "Arena", FakeArena),
                mock.patch.object(pipeline.torch.cuda, "is_available", return_value=False),
                mock.patch.object(pipeline, "ThermalGuard"),
            ):
                self.assertEqual(pipeline.run(args), 0)
            self.assertEqual(captured.get("num_simulations"), 77)

    def test_eval_logs_score_rate_and_wdl(self) -> None:
        FakeWorker.outcomes = [([("s", "p", "z", 1.0)], "CHECKMATE", 4)]
        with tempfile.TemporaryDirectory() as tmp:
            paths = RunPaths.from_value(tmp)
            paths.ensure()
            torch.save({"w": 0}, paths.champion_weights)
            args = pipeline.parse_args(_baseline_args(tmp, arena_games="2"))

            class FakeArena:
                def __init__(self, **_kwargs):
                    self.last_games = 2
                    self.last_wins = 1
                    self.last_losses = 0
                    self.last_draws = 1
                    self.last_win_rate = (1 + 0.5 * 1) / 2

                def evaluate(self, **_kwargs):
                    return False

            with (
                mock.patch.object(pipeline, "SelfPlayWorker", FakeWorker),
                mock.patch.object(pipeline, "train", return_value=_train_result(4)),
                mock.patch.object(pipeline, "Arena", FakeArena),
                mock.patch.object(pipeline.torch.cuda, "is_available", return_value=False),
                mock.patch.object(pipeline, "ThermalGuard"),
            ):
                self.assertEqual(pipeline.run(args), 0)

            records = [
                json.loads(line) for line in paths.metrics_path.read_text().splitlines()
            ]
            eval_rows = [r for r in records if r.get("event") == "baseline_eval"]
            self.assertEqual(len(eval_rows), 1)
            row = eval_rows[0]
            self.assertEqual(row["wins"], 1)
            self.assertEqual(row["draws"], 1)
            self.assertEqual(row["losses"], 0)
            self.assertAlmostEqual(row["score_rate"], 0.75)
            complete = [r for r in records if r.get("event") == "iteration_complete"][-1]
            self.assertAlmostEqual(complete["score_rate"], 0.75)
            self.assertEqual(complete["cumulative_optimizer_steps"], 4)

    def test_eval_does_not_mutate_start_mix(self) -> None:
        FakeWorker.outcomes = [
            ([("s", "p", "z", 1.0)], "CHECKMATE", 4),
            ([("s", "p", "z", 1.0)], "CHECKMATE", 4),
        ]
        kwargs_log = []

        class RecordingWorker(FakeWorker):
            def play_game(self, **kwargs):
                kwargs_log.append(dict(kwargs))
                return super().play_game(**kwargs)

        with tempfile.TemporaryDirectory() as tmp:
            paths = RunPaths.from_value(tmp)
            paths.ensure()
            torch.save({"w": 0}, paths.champion_weights)
            args = pipeline.parse_args(
                [
                    "--no-tui",
                    "--output-dir",
                    tmp,
                    "--train-starts",
                    "standard",
                    "--no-resume",
                    "--mate-exam-every",
                    "0",
                    "--iterations",
                    "2",
                    "--games",
                    "1",
                    "--arena-games",
                    "2",
                    "--time-limit-hours",
                    "1",
                    "--checkpoint-every-updates",
                    "4",
                ]
            )

            class FakeArena:
                def __init__(self, **_kwargs):
                    self.last_games = 2
                    self.last_wins = 1
                    self.last_losses = 1
                    self.last_draws = 0
                    self.last_win_rate = 0.5

                def evaluate(self, **_kwargs):
                    return False

            with (
                mock.patch.object(pipeline, "SelfPlayWorker", RecordingWorker),
                mock.patch.object(pipeline, "train", return_value=_train_result(4)),
                mock.patch.object(pipeline, "Arena", FakeArena),
                mock.patch.object(pipeline.torch.cuda, "is_available", return_value=False),
                mock.patch.object(pipeline, "ThermalGuard"),
            ):
                self.assertEqual(pipeline.run(args), 0)

        self.assertEqual(len(kwargs_log), 2)
        for call in kwargs_log:
            self.assertEqual(call.get("train_starts"), "standard")
            self.assertIsNone(call.get("weights"))


class BaselineSmokeTests(unittest.TestCase):
    def test_one_iteration_baseline_smoke(self) -> None:
        FakeWorker.outcomes = [([("s", "p", "z", 1.0)], "CHECKMATE", 4)]
        with tempfile.TemporaryDirectory() as tmp:
            args = pipeline.parse_args(_baseline_args(tmp))
            with (
                mock.patch.object(pipeline, "SelfPlayWorker", FakeWorker),
                mock.patch.object(pipeline, "train", return_value=_train_result(4)),
                mock.patch.object(pipeline.torch.cuda, "is_available", return_value=False),
                mock.patch.object(pipeline, "ThermalGuard"),
            ):
                self.assertEqual(pipeline.run(args), 0)
            paths = RunPaths.from_value(tmp)
            self.assertTrue(paths.checkpoint_path(1).exists())
            self.assertTrue(paths.latest_weights.exists())
            ckpt = load_checkpoint(paths.checkpoint_path(1))
            self.assertEqual(ckpt["metadata"]["train_starts"], "standard")
            self.assertEqual(ckpt["metadata"]["cumulative_optimizer_steps"], 4)
            records = [
                json.loads(line) for line in paths.metrics_path.read_text().splitlines()
            ]
            complete = [r for r in records if r.get("event") == "iteration_complete"][-1]
            self.assertEqual(complete["train_starts"], "standard")
            self.assertIsNone(complete.get("curriculum_weights"))


class BaselineDefaultsTests(unittest.TestCase):
    def test_curriculum_default_unchanged(self) -> None:
        args = pipeline.parse_args([])
        self.assertEqual(args.train_starts, "curriculum")
        self.assertTrue(args.curriculum_gate)
        self.assertEqual(args.mate_exam_every, 50)
        self.assertEqual(args.checkpoint_every_updates, 0)

    def test_standard_defaults_checkpoint_every_updates(self) -> None:
        args = pipeline.parse_args(["--train-starts", "standard"])
        # Default applied inside run(); parse leaves 0 then run sets it.
        self.assertEqual(args.checkpoint_every_updates, 0)
        with tempfile.TemporaryDirectory() as tmp:
            args = pipeline.parse_args(
                [
                    "--no-tui",
                    "--train-starts",
                    "standard",
                    "--no-resume",
                    "--output-dir",
                    tmp,
                    "--iterations",
                    "1",
                    "--games",
                    "1",
                    "--mate-exam-every",
                    "0",
                    "--time-limit-hours",
                    "1",
                ]
            )
            FakeWorker.outcomes = [([("s", "p", "z", 1.0)], "CHECKMATE", 4)]
            with (
                mock.patch.object(pipeline, "SelfPlayWorker", FakeWorker),
                mock.patch.object(
                    pipeline, "train", return_value=_train_result(64)
                ) as train_mock,
                mock.patch.object(pipeline.torch.cuda, "is_available", return_value=False),
                mock.patch.object(pipeline, "ThermalGuard"),
            ):
                self.assertEqual(pipeline.run(args), 0)
            self.assertEqual(
                train_mock.call_args.kwargs["max_updates"],
                pipeline.DEFAULT_BASELINE_CHECKPOINT_UPDATES,
            )


if __name__ == "__main__":
    unittest.main()
