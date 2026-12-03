"""Float32 matmul precision shared by the training entry points."""

from __future__ import annotations

import os

import torch as th

MATMUL_PRECISION_ENV_VAR = "LIJEPA_MATMUL_PRECISION"
DEFAULT_MATMUL_PRECISION = "medium"
VALID_MATMUL_PRECISIONS: tuple[str, ...] = ("medium", "high", "highest")


def set_matmul_precision() -> None:
    """Sets torch's float32 matmul precision from `LIJEPA_MATMUL_PRECISION`.

    The variable accepts `medium`, `high` or `highest`; unset means `medium`.

    Raises:
        ValueError: If the variable holds any other value.
    """
    precision = os.environ.get(MATMUL_PRECISION_ENV_VAR, DEFAULT_MATMUL_PRECISION)
    if precision not in VALID_MATMUL_PRECISIONS:
        raise ValueError(
            f"{MATMUL_PRECISION_ENV_VAR}={precision!r}; expected one of {VALID_MATMUL_PRECISIONS}"
        )
    th.set_float32_matmul_precision(precision)


def set_matmul_precision_for_trainer(trainer_precision: str) -> None:
    """Selects `highest` float32 matmul precision when training runs in full float32.

    Full-float32 training (`32-true`) exists to be numerically exact, so TF32 matmuls would
    defeat it. Other trainer precisions keep whatever `set_matmul_precision` selected.

    Args:
        trainer_precision: The Lightning trainer's `precision` string.
    """
    if trainer_precision == "32-true":
        th.set_float32_matmul_precision("highest")
