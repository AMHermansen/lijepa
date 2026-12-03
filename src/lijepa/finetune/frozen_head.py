"""Interface a frozen-encoder finetuner offers to the closed-form head fit."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Generic, Literal, TypeAlias, TypedDict, TypeVar

from torch import Tensor, nn

from lijepa.data.part_feature_dataset import ParTBatch

FitLossKind: TypeAlias = Literal["cross_entropy", "binary_cross_entropy"]

# Functional TypedDict form: the keys are logged metric names containing "/",
# which class syntax cannot express.
ClassifierValidationMetrics = TypedDict(
    "ClassifierValidationMetrics", {"val/acc": float}
)
CwolaValidationMetrics = TypedDict(
    "CwolaValidationMetrics", {"val/acc": float, "val/sic": float}
)

BatchT = TypeVar("BatchT", bound=ParTBatch)


def require_linear_head(head: nn.Module) -> nn.Linear:
    """Return `head` if it is an `nn.Linear`, otherwise raise.

    Args:
        head: The trainable task head of a finetuner.

    Returns:
        The same module, typed as `nn.Linear`.

    Raises:
        ValueError: If `head` is not an `nn.Linear` (for example an MLP head).
    """
    if not isinstance(head, nn.Linear):
        raise ValueError(
            "Fitting a frozen head needs head_type='linear' (or None), "
            f"got {type(head).__name__}"
        )
    return head


class FrozenHeadTask(ABC, Generic[BatchT]):
    """What the frozen-head fit needs from a finetuner with a frozen encoder and pooling.

    The fit encodes every batch once into pooled features, fits the linear task
    head on them, and scores it with the finetuner's own validation metrics.
    """

    @property
    @abstractmethod
    def fit_loss_kind(self) -> FitLossKind:
        """Loss the head fit minimises: multiclass or single-logit binary cross-entropy."""

    @abstractmethod
    def pooled_features(self, batch: BatchT) -> Tensor:
        """Encode and pool a batch into the task head's input.

        Args:
            batch: A batch from the data loader.

        Returns:
            Pooled embedding of shape (batch, embedding_dim).
        """

    @abstractmethod
    def fit_targets(self, batch: BatchT) -> Tensor:
        """Per-jet targets the head fit trains on.

        Args:
            batch: A batch from the data loader.

        Returns:
            Class indices of shape (batch,) for cross-entropy, or float targets of
            shape (batch,) for binary cross-entropy.
        """

    @abstractmethod
    def evaluation_labels(self, batch: BatchT) -> Tensor:
        """Per-jet true labels the validation metrics are computed against.

        Args:
            batch: A batch from the data loader.

        Returns:
            True labels of shape (batch,).
        """

    @abstractmethod
    def linear_task_head(self) -> nn.Linear:
        """The trainable task head, for assigning fitted weights and bias.

        Returns:
            The head as an `nn.Linear`.

        Raises:
            ValueError: If the head is not linear.
        """

    @abstractmethod
    def reset_validation_metrics(self) -> None:
        """Clear the accumulated state of the validation metrics."""

    @abstractmethod
    def update_validation_metrics(self, logits: Tensor, labels: Tensor) -> None:
        """Accumulate the validation metrics, as `validation_step` does.

        Args:
            logits: Task head output; shape (batch, num_classes) for the
                classifier, (batch,) for CWoLa.
            labels: True labels of shape (batch,), as `evaluation_labels`
                returns them for the batch the logits came from.
        """

    @abstractmethod
    def compute_validation_metrics(
        self,
    ) -> ClassifierValidationMetrics | CwolaValidationMetrics:
        """Final validation metrics over everything accumulated since the last reset.

        Returns:
            Mapping from logged metric name (`val/acc`, plus `val/sic` for CWoLa)
            to value.
        """
