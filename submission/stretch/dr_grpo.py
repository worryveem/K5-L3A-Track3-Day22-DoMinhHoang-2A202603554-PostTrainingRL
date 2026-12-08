"""Bonus S4: Dr. GRPO objective variant (unscaled advantage + constant-length loss)."""

from __future__ import annotations

from typing import Sequence


def dr_grpo_advantages(rewards: Sequence[float]) -> list[float]:
    """Compute Dr. GRPO advantages without std division: A_i = r_i - mean(r)."""
    if not rewards:
        return []
    mean_r = sum(rewards) / len(rewards)
    return [r - mean_r for r in rewards]


def dr_grpo_loss(
    token_losses: Sequence[Sequence[float]],
    mask: Sequence[Sequence[int]],
    max_completion_length: int,
) -> float:
    """Aggregate masked token losses divided by (N * max_completion_length)."""
    if not token_losses:
        return 0.0
    if max_completion_length <= 0:
        raise ValueError("max_completion_length must be positive")
    total = 0.0
    for seq_losses, seq_mask in zip(token_losses, mask, strict=True):
        for loss_val, m in zip(seq_losses, seq_mask, strict=True):
            if m:
                total += loss_val
    return total / (len(token_losses) * max_completion_length)
