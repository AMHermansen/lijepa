"""DINO/iBOT-style teacher-student cross-entropy loss, for RINO SSL pretraining.

Independent reimplementation of github.com/zichunhao/RINO's loss: a
Sinkhorn-Knopp-centered, temperature-sharpened teacher target, cross-entropy
against a temperature-scaled student distribution. `RINO` builds two
independent `DINOLoss` instances (one for the pooled/CLS-level DINO loss, one
for the per-particle iBOT loss) sharing this one class.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from ml_utils.torch_utils.sinkhorn_knopp import sinkhorn_knopp


_CENTERING_EPS = 1e-8


@dataclass
class DINOLossConfig:
    """Hyperparameters for `DINOLoss`.

    Parameters:
        student_temp: Fixed temperature scaling the student's logits before
            `log_softmax`.
        sinkhorn_iters: Number of alternating row/column normalization
            iterations used to center the teacher's logits (see
            `DINOLoss.teacher_targets`).
    """

    student_temp: float = 0.10
    sinkhorn_iters: int = 3


class DINOLoss(nn.Module):
    """Sinkhorn-Knopp-centered, temperature-sharpened cross-entropy loss.

    Stateless (no running buffers): Sinkhorn-Knopp recomputes the teacher's
    centering from scratch on every call, unlike an EMA-centered variant.

    Args:
        config: Loss hyperparameters. Defaults to `DINOLossConfig()`.
    """

    def __init__(self, config: DINOLossConfig | None = None) -> None:
        super().__init__()
        self._config = config if config is not None else DINOLossConfig()

    def teacher_targets(self, teacher_logits: Tensor, teacher_temp: float) -> Tensor:
        """Center and sharpen the teacher's logits into a soft target distribution.

        Exponentiates the temperature-scaled logits (non-negative, as
        `sinkhorn_knopp` requires), applies Sinkhorn-Knopp's alternating
        row/column normalization to balance the assignment across both rows
        (samples/tokens) and columns (prototypes) - discouraging the teacher
        from collapsing onto a small subset of prototypes - then renormalizes
        each row to sum to 1, so the result is a valid per-row probability
        distribution usable directly as a cross-entropy soft label.

        Args:
            teacher_logits: Teacher head output. Shape (num_rows, output_dim).
                Expected to come from a no-grad teacher forward pass.
            teacher_temp: Temperature dividing `teacher_logits` before the
                Sinkhorn-Knopp normalization.

        Returns:
            Row-normalized soft targets. Shape (num_rows, output_dim).
        """
        # Subtract each row's max before exponentiating (standard log-sum-exp
        # stability trick) - a per-row constant shift cancels out under the
        # row-renormalization below, so this does not change the result.
        shifted = teacher_logits - teacher_logits.max(dim=-1, keepdim=True).values
        exp_logits = (shifted / teacher_temp).exp()
        balanced = sinkhorn_knopp(
            exp_logits, dim1=-2, dim2=-1, num_iters=self._config.sinkhorn_iters
        )
        return balanced / balanced.sum(dim=-1, keepdim=True).clamp(min=_CENTERING_EPS)

    def forward(self, student_logits: Tensor, teacher_targets: Tensor) -> Tensor:
        """Per-row cross-entropy between the student's distribution and `teacher_targets`.

        Args:
            student_logits: Student head output. Shape (num_rows, output_dim).
            teacher_targets: Soft target distribution from `teacher_targets`,
                aligned 1:1 with `student_logits` by row. Treated as a fixed
                label (no gradient flows into it here, since it is expected
                to already come from a no-grad teacher forward pass).

        Returns:
            Per-row cross-entropy. Shape (num_rows,). Caller reduces (e.g.
            averages over pairs/tokens/batch).
        """
        student_log_probs = F.log_softmax(
            student_logits / self._config.student_temp, dim=-1
        )
        return -(teacher_targets * student_log_probs).sum(dim=-1)
