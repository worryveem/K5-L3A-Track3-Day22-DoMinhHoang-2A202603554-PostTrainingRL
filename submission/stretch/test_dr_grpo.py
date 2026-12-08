"""Hand-computed tests for Bonus S4 Dr. GRPO objective variant."""

from __future__ import annotations

import math

from submission.stretch.dr_grpo import dr_grpo_advantages, dr_grpo_loss


def test_dr_grpo_advantages_hand_computed() -> None:
    # Rewards [1.0, 0.0, 0.0, 1.0] -> mean = 0.5 -> A = [0.5, -0.5, -0.5, 0.5]
    # Unlike standard GRPO (which divides by sample std ~ 0.577), Dr. GRPO keeps 0.5.
    adv = dr_grpo_advantages([1.0, 0.0, 0.0, 1.0])
    assert [round(x, 6) for x in adv] == [0.5, -0.5, -0.5, 0.5]

    # Zero-std group -> all advantages 0.0
    assert dr_grpo_advantages([1.0, 1.0, 1.0, 1.0]) == [0.0, 0.0, 0.0, 0.0]


def test_dr_grpo_loss_hand_computed() -> None:
    # Two sequences, max_completion_length = 4.
    # Seq 1: 2 active tokens with losses [-1.0, -2.0] (sum = -3.0)
    # Seq 2: 3 active tokens with losses [0.5, 0.5, 1.0] (sum = 2.0), 1 masked token ignored
    # Total masked loss = -1.0; denominator = N * L_max = 2 * 4 = 8 -> -0.125.
    loss = dr_grpo_loss(
        token_losses=[[-1.0, -2.0, 99.0, 99.0], [0.5, 0.5, 1.0, 99.0]],
        mask=[[1, 1, 0, 0], [1, 1, 1, 0]],
        max_completion_length=4,
    )
    assert math.isclose(loss, -0.125, rel_tol=1e-9)
