"""Interface for SSL modules that run their validation-time encoding outside a Trainer."""

from __future__ import annotations

from abc import ABC, abstractmethod

from torch import Tensor

from lijepa.data.part_feature_dataset import ParTBatch


class ProbePassSource(ABC):
    """SSL module whose probe-head inputs can be produced for a batch without logging."""

    @abstractmethod
    def probe_pass(self, batch: ParTBatch) -> Tensor | None:
        """Runs the validation-time encoding that feeds the probe heads.

        The probe heads receive their inputs as in validation; callers observe them with
        forward hooks on the linear probe heads.

        Args:
            batch: Validation or training batch.

        Returns:
            Class labels aligned row by row with the probe-head inputs, shape (num_jets,); None
            when the batch produced no probe input.
        """
