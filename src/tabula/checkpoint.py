"""Load model weights with an exact input-channel match (v4.1).

Zero-padding 13 → 20 planes is not allowed. A Run #2 checkpoint must load into
a 13-plane net; a 20-plane checkpoint must not silently become a 13-plane player.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from tabula.game.encoder import INPUT_PLANES

START_CONV_KEY = "start_block.0.weight"


def adapt_model_state_dict(
    model: nn.Module,
    state: dict[str, Any],
) -> dict[str, Any]:
    """Return the state dict after verifying the first-conv channel count matches.

    Raises ValueError when input channels disagree (including old 20-plane files).
    """
    adapted = {k: v for k, v in state.items()}
    if START_CONV_KEY not in adapted or START_CONV_KEY not in model.state_dict():
        return adapted

    old_weight = adapted[START_CONV_KEY]
    new_weight = model.state_dict()[START_CONV_KEY]

    if old_weight.shape == new_weight.shape:
        return adapted

    raise ValueError(
        f"Cannot load conv weights: checkpoint {tuple(old_weight.shape)} "
        f"vs model {tuple(new_weight.shape)}. "
        f"v4.1 requires an exact {INPUT_PLANES}-plane match "
        "(no 13→20 zero-pad)."
    )


def load_model_weights(
    model: nn.Module,
    state: dict[str, Any] | None,
    *,
    strict: bool = True,
) -> bool:
    """Load weights into model. Requires exact input-channel match.

    Returns False always (no padding path). Kept as bool for call-site compatibility.
    """
    if state is None:
        return False
    adapted = adapt_model_state_dict(model, state)
    model.load_state_dict(adapted, strict=strict)
    return False


def load_training_state(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    checkpoint: dict[str, Any],
) -> bool:
    """Restore a training checkpoint. Optimizer and scheduler load with the model."""

    load_model_weights(model, checkpoint["model_state"])
    optimizer.load_state_dict(checkpoint["optimizer_state"])
    scheduler.load_state_dict(checkpoint["scheduler_state"])
    return False


def assert_input_planes(model: nn.Module, expected: int = INPUT_PLANES) -> None:
    weight = model.state_dict()[START_CONV_KEY]
    if weight.shape[1] != expected:
        raise ValueError(f"model expects {weight.shape[1]} input planes, want {expected}")
