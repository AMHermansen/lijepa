"""Fits converged linear and MLP probes on the probe-head inputs of a pretrained SSL checkpoint.

Model and data come from the pretrain registry's config flags (any argument not listed below is
forwarded to `SSLPretrainCLI`), so the module matches the checkpoint's architecture or the strict
state-dict load fails.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import torch as th
from lightning import LightningModule
from torch import Tensor

from lijepa.scripts.pretrain_main import SSLPretrainCLI
from lijepa.ssl.converged_probe import (
    HeadFeatures,
    HeadResult,
    ProbeFit,
    collect_probe_features,
    fit_linear_probe,
    fit_mlp_probe,
)
from lijepa.ssl.converged_probe_report import (
    ConvergedProbeReport,
    FitReport,
    HeadReport,
)
from lijepa.ssl.probe_pass import ProbePassSource
from lijepa.ssl.representation_probe import ProbeConfig
from ml_utils.lightning_utils import allow_lightning_config_in_checkpoints


def load_encoder_weights(module: LightningModule, state_dict: dict[str, Tensor]) -> None:
    """Loads a checkpoint, requiring every key outside the probe heads and frozen tokenizer to match.

    Args:
        module: Module built from the registry config.
        state_dict: Checkpoint state dict.

    Raises:
        RuntimeError: If a missing or unexpected key lies outside the probe heads and tokenizer.
    """
    result = module.load_state_dict(state_dict, strict=False)
    mismatched = [key for key in (*result.missing_keys, *result.unexpected_keys) if not _is_ignorable(key)]
    if mismatched:
        raise RuntimeError(f"Checkpoint does not match the module; offending keys: {mismatched[:10]}")
    ignored = len(result.missing_keys) + len(result.unexpected_keys)
    logging.getLogger(__name__).info("Ignored %d probe-head or tokenizer keys", ignored)


def build_report(
    train: dict[str, HeadFeatures],
    val: dict[str, HeadFeatures],
    probe_config: ProbeConfig,
) -> ConvergedProbeReport:
    """Fits the linear and MLP probes of every head and assembles the report.

    Args:
        train: Head name to training features.
        val: Head name to validation features.
        probe_config: Class count and MLP shape of the pretraining probes.

    Returns:
        The report; the first head in registration order is the primary head.
    """
    heads: dict[str, HeadReport] = {}
    for head_name, head_train in train.items():
        result = HeadResult(
            linear=fit_linear_probe(head_train, val[head_name], probe_config.num_jet_classes),
            mlp=fit_mlp_probe(
                head_train,
                val[head_name],
                probe_config.num_jet_classes,
                probe_config.mlp_hidden_dim,
                probe_config.mlp_num_layers,
            ),
        )
        heads[head_name] = HeadReport(linear=_fit_report(result.linear), mlp=_fit_report(result.mlp))
    return ConvergedProbeReport(primary_head=next(iter(train)), heads=heads)


def main() -> None:
    """CLI entry point: loads the checkpoint, collects probe inputs, fits the probes, writes JSON."""
    logging.basicConfig(level=logging.INFO, stream=sys.stdout)
    allow_lightning_config_in_checkpoints()
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-jets", type=int, default=1_000_000)
    parser.add_argument("--val-jets", type=int, default=100_000)
    args, cli_args = parser.parse_known_args()

    cli = SSLPretrainCLI(args=[*cli_args, "--trainer.logger=false"], run=False)
    module: LightningModule = cli.model
    if not isinstance(module, ProbePassSource):
        raise TypeError(f"{type(module).__name__} does not implement ProbePassSource")
    state = th.load(args.checkpoint, map_location="cpu", weights_only=False)
    load_encoder_weights(module, state["state_dict"])
    device = th.device("cuda" if th.cuda.is_available() else "cpu")
    module.to(device).eval()

    datamodule = cli.datamodule
    datamodule.setup("fit")
    precision = str(cli.config.trainer.precision)
    train = collect_probe_features(module, iter(datamodule.train_dataloader()), args.train_jets, device, precision)
    val = collect_probe_features(module, iter(datamodule.val_dataloader()), args.val_jets, device, precision)
    parsed = cli.config.probe
    probe_config = ProbeConfig(
        num_jet_classes=int(parsed.num_jet_classes),
        mlp_hidden_dim=int(parsed.mlp_hidden_dim),
        mlp_num_layers=int(parsed.mlp_num_layers),
        loss_weight=float(parsed.loss_weight),
        update_every_n=int(parsed.update_every_n),
    )
    report = build_report(train, val, probe_config)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))


def _is_ignorable(key: str) -> bool:
    """Whether a state-dict key belongs to a probe head (refitted here) or the frozen tokenizer."""
    parts = key.split(".")
    return parts[0] == "_tokenizer" or any(part.endswith("probe") or part in ("_linear_probe", "_mlp_probe") for part in parts)


def _fit_report(fit: ProbeFit) -> FitReport:
    """Converts a `ProbeFit` to its JSON form."""
    return FitReport(val_accuracy=fit.val_accuracy, iterations=fit.iterations, converged=fit.converged)


if __name__ == "__main__":
    main()
