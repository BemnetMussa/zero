"""v4.1 encoder (13 planes) + exact-match warm-start (no 13→20 pad)."""

import unittest

import chess
import torch

from tabula.checkpoint import adapt_model_state_dict, load_model_weights
from tabula.game.encoder import INPUT_PLANES, encode_board
from tabula.model.model import TabulaNet


class EncoderPlaneTests(unittest.TestCase):
    def test_encoder_shape_is_13_planes(self) -> None:
        board = chess.Board()
        tensor = encode_board(board)
        self.assertEqual(INPUT_PLANES, 13)
        self.assertEqual(tensor.shape, (INPUT_PLANES, 8, 8))
        self.assertEqual(str(tensor.dtype), "float32")
        self.assertEqual(float(tensor[12].mean()), 1.0)  # White to move

    def test_black_to_move_colour_plane(self) -> None:
        board = chess.Board()
        board.push_san("e4")
        tensor = encode_board(board)
        self.assertEqual(float(tensor[12].mean()), 0.0)  # Black to move


class WarmStartTests(unittest.TestCase):
    def test_13_channel_exact_match_loads(self) -> None:
        old = TabulaNet(num_res_blocks=2, input_planes=13)
        new = TabulaNet(num_res_blocks=2, input_planes=13)
        old_state = old.state_dict()
        adapted = adapt_model_state_dict(new, old_state)
        self.assertEqual(adapted["start_block.0.weight"].shape[1], 13)
        self.assertFalse(load_model_weights(new, old_state))
        out = new(torch.zeros(1, 13, 8, 8))
        self.assertEqual(out[0].shape[-1], 4672)

    def test_20_channel_checkpoint_is_refused(self) -> None:
        wide = TabulaNet(num_res_blocks=2, input_planes=20)
        narrow = TabulaNet(num_res_blocks=2, input_planes=13)
        with self.assertRaises(ValueError) as ctx:
            adapt_model_state_dict(narrow, wide.state_dict())
        self.assertIn("exact", str(ctx.exception).lower())
        with self.assertRaises(ValueError):
            load_model_weights(narrow, wide.state_dict())


if __name__ == "__main__":
    unittest.main()
