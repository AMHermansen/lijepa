"""Schema, path and reader of the converged-probe JSON written for each pretrain checkpoint."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Literal, TypedDict

REPORT_FILENAME = "converged_probe.json"


class FitReport(TypedDict):
    """JSON form of one probe fit."""

    val_accuracy: float
    iterations: int
    converged: bool


class HeadReport(TypedDict):
    """JSON form of one head's linear and MLP fits."""

    linear: FitReport
    mlp: FitReport


class ConvergedProbeReport(TypedDict):
    """JSON written by `lijepa-fit-converged-probe`."""

    primary_head: str
    heads: dict[str, HeadReport]


def converged_probe_path(pretrain_root: Path, run: str, seed: int | str) -> Path:
    """Path of a pretrain run's converged-probe report.

    Args:
        pretrain_root: Root of the pretrain outputs.
        run: Pretrain registry run name.
        seed: Pretrain seed.

    Returns:
        `<root>/<run>/ssl/seed<seed>/converged_probe.json`.
    """
    return pretrain_root / run / "ssl" / f"seed{seed}" / REPORT_FILENAME


def read_converged_probe_accuracy(path: Path, probe: Literal["linear", "mlp"]) -> float:
    """Validation accuracy of the primary head's converged probe.

    Args:
        path: Report JSON.
        probe: Probe type.

    Returns:
        Validation accuracy. A linear fit that did not converge raises; an MLP fit that did not
        converge is a lower bound and is reported on stderr.

    Raises:
        RuntimeError: If the linear probe did not converge.
    """
    report: ConvergedProbeReport = json.loads(path.read_text())
    fit = report["heads"][report["primary_head"]][probe]
    if not fit["converged"]:
        if probe == "linear":
            raise RuntimeError(f"Linear probe in {path} did not converge in {fit['iterations']} iterations")
        print(f"warning: MLP probe in {path} hit the iteration cap; accuracy is a lower bound", file=sys.stderr)
    return fit["val_accuracy"]
