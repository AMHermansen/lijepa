"""Plot converged probe accuracy against the swept value of a view sweep.

Each swept value maps to a registry pretrain run; its linear and MLP probe accuracies come from
that run's `converged_probe.json` (fitted on the frozen best pretrain checkpoint). The CSV lists
every plotted number.

Examples:
    scripts/plot_view_sweeps.py --sweep-config workflow/config/lejepa_views_sweep.yaml \
        --output-dir plots/lejepa_views_sweep
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Literal, TypedDict, cast

import matplotlib.pyplot as plt
from omegaconf import OmegaConf

from lijepa.plotting import (
    PRIMARY_INK,
    standard_style,
    hue_for,
    publication_figsize,
    save_figure,
)
from lijepa.ssl.converged_probe_report import (
    converged_probe_path,
    read_converged_probe_accuracy,
)

# Smallest visible y-range, so seed-level noise is not stretched into a trend.
MIN_Y_SPAN = 0.02

ProbeKind = Literal["linear", "mlp"]
PROBE_LABELS: dict[ProbeKind, str] = {"linear": "Linear probe", "mlp": "MLP probe"}
PROBE_MARKERS: dict[ProbeKind, str] = {"linear": "o", "mlp": "s"}


class SweepConfig(TypedDict):
    """The sweep config fields this script reads."""

    sweep_name: str
    x_label: str
    seeds: list[int]
    sweep_runs: dict[str, str]


class ProbeResult(TypedDict):
    """One (swept value, seed, probe) accuracy."""

    sweep_value: float
    run: str
    seed: int
    probe: str
    accuracy: float


def load_sweep_config(path: Path) -> SweepConfig:
    """Loads the sweep config fields this script needs.

    Args:
        path: Sweep workflow config YAML.

    Returns:
        The sweep name, axis label, seeds and swept-value-to-run mapping.
    """
    raw = cast(
        "dict[str, object]", OmegaConf.to_container(OmegaConf.load(path), resolve=True)
    )
    return SweepConfig(
        sweep_name=str(raw["sweep_name"]),
        x_label=str(raw["x_label"]),
        seeds=[int(seed) for seed in cast("list[int]", raw["seeds"])],
        sweep_runs={
            str(value): str(run)
            for value, run in cast("dict[str, str]", raw["sweep_runs"]).items()
        },
    )


def collect_results(config: SweepConfig, pretrain_root: Path) -> list[ProbeResult]:
    """Reads the converged probe accuracies of every run that has a report.

    Args:
        config: Sweep config.
        pretrain_root: Root of the pretrain outputs.

    Returns:
        One row per (swept value, seed, probe) with a report; runs without one are named on stderr.
    """
    rows: list[ProbeResult] = []
    for value, run in config["sweep_runs"].items():
        for seed in config["seeds"]:
            report_path = converged_probe_path(pretrain_root, run, seed)
            if not report_path.exists():
                print(f"missing converged probe: {report_path}", file=sys.stderr)
                continue
            for probe in PROBE_LABELS:
                rows.append(
                    ProbeResult(
                        sweep_value=float(value),
                        run=run,
                        seed=seed,
                        probe=PROBE_LABELS[probe],
                        accuracy=read_converged_probe_accuracy(report_path, probe),
                    )
                )
    return sorted(rows, key=lambda row: (row["sweep_value"], row["seed"], row["probe"]))


def write_csv(rows: Sequence[ProbeResult], output_path: Path) -> None:
    """Writes the per-probe results to a CSV.

    Args:
        rows: Probe results.
        output_path: CSV destination.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(ProbeResult.__annotations__))
        writer.writeheader()
        writer.writerows(rows)


def plot_sweep(
    rows: Sequence[ProbeResult], config: SweepConfig, path_stem: Path
) -> None:
    """Draws probe accuracy against the swept value, one line per probe type.

    Args:
        rows: Probe results.
        config: Sweep config, for the axis label.
        path_stem: Output path stem; PDF and PNG are written.
    """
    color = hue_for("lgatr")
    with standard_style():
        figure, axes = plt.subplots(figsize=publication_figsize(2))
        for probe, label in PROBE_LABELS.items():
            probe_rows = [row for row in rows if row["probe"] == label]
            axes.plot(
                [row["sweep_value"] for row in probe_rows],
                [row["accuracy"] for row in probe_rows],
                color=color,
                marker=PROBE_MARKERS[probe],
                linestyle="-" if probe == "mlp" else "--",
                label=label,
            )
        values = sorted({row["sweep_value"] for row in rows})
        axes.set_xticks(values)
        accuracies = [row["accuracy"] for row in rows]
        center = (min(accuracies) + max(accuracies)) / 2
        half_span = max((max(accuracies) - min(accuracies)) * 0.6, MIN_Y_SPAN / 2)
        axes.set_ylim(center - half_span, center + half_span)
        axes.set_xlabel(config["x_label"])
        axes.set_ylabel("Converged probe accuracy")
        axes.tick_params(colors=PRIMARY_INK)
        axes.legend()
        save_figure(figure, path_stem)
        plt.close(figure)


def main() -> None:
    """CLI entry point: collects the converged probes, writes the CSV and the figure."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--sweep-config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--pretrain-root", type=Path, required=True)
    args = parser.parse_args()

    config = load_sweep_config(args.sweep_config)
    rows = collect_results(config, args.pretrain_root)
    if not rows:
        raise SystemExit(f"no converged probes under {args.pretrain_root}")
    stem = args.output_dir / config["sweep_name"]
    write_csv(rows, stem.with_suffix(".csv"))
    plot_sweep(rows, config, stem)
    print(f"wrote {stem}.csv, .png and .pdf", file=sys.stderr)


if __name__ == "__main__":
    main()
