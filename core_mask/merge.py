"""Component-wise mask merge: M <- m ⊙ Mc + (1-m) ⊙ Mu."""

from __future__ import annotations

import torch


def merge_masked(
    constrained: torch.Tensor,
    unconstrained: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Blend constrained and unconstrained tensors with a binary mask.

    Args:
        constrained: Mc components (same shape as unconstrained).
        unconstrained: Mu components.
        mask: Binary (or soft) mask broadcastable to the tensors. Values in
            {0, 1} follow Algorithm 1: 1 keeps constrained, 0 keeps unconstrained.

    Returns:
        Merged tensor M = m ⊙ Mc + (1 − m) ⊙ Mu.
    """
    if constrained.shape != unconstrained.shape:
        raise ValueError(
            f"shape mismatch: constrained {constrained.shape} vs "
            f"unconstrained {unconstrained.shape}"
        )
    mask = mask.to(dtype=constrained.dtype, device=constrained.device)
    inv = 1.0 - mask
    return mask * constrained + inv * unconstrained
