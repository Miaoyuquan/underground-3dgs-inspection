"""Opacity-Weighted Confidence Loss (OWCL) implementing Eqs. (4)-(5).

Paper reference: Section 3.3.1 (OWCL) & Section 3.3.2 (unweighted PTv3 baseline).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_inverse_log_class_weights(
    counts_or_freqs: np.ndarray | torch.Tensor | list[float],
    num_classes: int = 6,
    log_offset: float = 1.2,
) -> torch.Tensor:
    """Compute Eq. (4) inverse-logarithmic class weights: w_c = 1 / ln(1.2 + Freq_c).

    Args:
        counts_or_freqs: Non-negative class counts or frequencies of length C.
        num_classes: Expected number of semantic classes (default 6).
        log_offset: Offset inside natural logarithm (default 1.2).

    Returns:
        1D float32 tensor of weights w_c of shape (num_classes,).
    """
    arr = torch.as_tensor(counts_or_freqs, dtype=torch.float64).reshape(-1)
    if arr.numel() != num_classes:
        raise ValueError(f"Expected {num_classes} class frequencies, got {arr.numel()}.")
    total = arr.sum()
    if total <= 0:
        freqs = torch.full((num_classes,), 1.0 / num_classes, dtype=torch.float64)
    else:
        freqs = arr.clamp_min(0.0) / total
    weights = 1.0 / torch.log(log_offset + freqs)
    return weights.float()


class OpacityWeightedConfidenceLoss(nn.Module):
    """Eqs. (4)-(5) Opacity-Weighted Confidence Loss (OWCL) & unweighted baseline.

    When `use_owcl=True` (M2 / M3):
        L_OWCL = (1 / N) * sum_{i=1}^N detach(alpha_i) * L_{cls, i}
    When `use_owcl=False` (M0 / M1 baseline):
        L_base = (1 / N) * sum_{i=1}^N L_{cls, i}
    """

    def __init__(
        self,
        class_freqs: np.ndarray | torch.Tensor | list[float] | None = None,
        num_classes: int = 6,
        log_offset: float = 1.2,
        use_owcl: bool = True,
        detach_opacity: bool = True,
        ignore_index: int = -1,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.log_offset = log_offset
        self.use_owcl = use_owcl
        self.detach_opacity = detach_opacity
        self.ignore_index = ignore_index

        if class_freqs is None:
            # Default balanced fallback until set from training split
            init_freqs = torch.full((num_classes,), 1.0 / num_classes)
        else:
            init_freqs = torch.as_tensor(class_freqs, dtype=torch.float32)

        weights = compute_inverse_log_class_weights(
            init_freqs, num_classes=num_classes, log_offset=log_offset
        )
        self.register_buffer("class_weights", weights)

    def set_class_frequencies(self, counts_or_freqs: np.ndarray | torch.Tensor | list[float]) -> None:
        """Update class weights from training split label distribution."""
        weights = compute_inverse_log_class_weights(
            counts_or_freqs, num_classes=self.num_classes, log_offset=self.log_offset
        ).to(self.class_weights.device)
        self.class_weights.copy_(weights)

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        opacity: torch.Tensor | None = None,
        use_owcl: bool | None = None,
    ) -> torch.Tensor:
        """Compute batch loss scalar matching Eqs. (4)-(5).

        Args:
            logits: Predicted class logits of shape (..., C).
            targets: Ground truth class indices of shape (...).
            opacity: Per-primitive opacity alpha_i in [0, 1] of shape (...).
            use_owcl: Optional runtime override of self.use_owcl.
        """
        active_owcl = self.use_owcl if use_owcl is None else use_owcl

        flat_logits = logits.reshape(-1, self.num_classes)
        flat_targets = targets.reshape(-1).long()
        valid_mask = flat_targets != self.ignore_index
        n_valid = int(valid_mask.sum().item())
        if n_valid == 0:
            return flat_logits.sum() * 0.0

        valid_logits = flat_logits[valid_mask]
        valid_targets = flat_targets[valid_mask]

        log_probs = F.log_softmax(valid_logits, dim=-1)
        target_log_probs = log_probs.gather(dim=-1, index=valid_targets.unsqueeze(-1)).squeeze(-1)
        w_y = self.class_weights.to(valid_logits.device)[valid_targets]
        l_cls = -w_y * target_log_probs  # Eq. (4)

        if active_owcl and opacity is not None:
            flat_alpha = opacity.reshape(-1)[valid_mask].to(valid_logits.dtype)
            if self.detach_opacity:
                flat_alpha = flat_alpha.detach()
            flat_alpha = flat_alpha.clamp(0.0, 1.0)
            # Eq. (5): strict 1/N normalization
            return (flat_alpha * l_cls).sum() / float(n_valid)

        return l_cls.sum() / float(n_valid)
