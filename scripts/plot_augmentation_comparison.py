"""Bar chart of augmentation-sweep probe accuracy across the sweep's arms.

Reads the `comparison_arms` and pretrain seed from
workflow/config/lejepa_augmentation_sweep.yaml, reads each arm's converged linear and MLP
probe accuracy from its converged-probe report, and draws a grouped bar chart.
`--group-by` selects the layout:

    augmentation  one group per probe type, bars per augmentation regime
    encoder       one group per augmentation regime, bars per encoder

`--augmentations` restricts the chart to a subset of `comparison_augmentation_order`.
`--probes` restricts it to one probe type, which `--group-by encoder` requires. Every figure is 15 cm wide and written as PDF and PNG. The aggregated numbers
are written next to the figure as a CSV.

Example:
    scripts/plot_augmentation_comparison.py --pretrain-root <root> --group-by encoder \
        --probes linear --output aug_by_encoder.png
"""

from __future__ import annotations

import argparse
import textwrap
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal, TypedDict, cast

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.patches import Patch
from omegaconf import OmegaConf

from lijepa.plotting import (
    GRID_COLOR,
    PRIMARY_INK,
    SECONDARY_INK,
    SURFACE_COLOR,
    LabelStyle,
    add_bottom_legend,
    augmentation_hue,
    publication_figsize,
    standard_style,
    hue_for,
    probe_accuracy_ylabel,
    render_targets,
    resolve_labels,
    save_figure,
    variant_label,
)
from lijepa.ssl.converged_probe_report import (
    converged_probe_path,
    read_converged_probe_accuracy,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = REPO_ROOT / "workflow/config/lejepa_augmentation_sweep.yaml"

# Metric base name -> x-axis group label.
PROBE_METRICS: tuple[tuple[str, str], ...] = (
    ("val/acc_probe_linear", "Linear probe"),
    ("val/acc_probe_mlp", "MLP probe"),
)

# --probes CLI choice -> the PROBE_METRICS entry it selects.
_PROBE_METRIC_BY_KEY: dict[str, tuple[str, str]] = {
    "linear": PROBE_METRICS[0],
    "mlp": PROBE_METRICS[1],
}


class ArmSpec(TypedDict):
    """One comparison arm: an augmentation-sweep point tagged by encoder + regime."""

    aug_point: str
    encoder: str
    augmentation: str


class ArmResult(TypedDict):
    """One arm's aggregated probe accuracy for one probe type."""

    aug_point: str
    encoder: str
    augmentation: str
    probe: str
    mean: float
    std: float
    num_seeds: int


class BarSpec(TypedDict):
    """Placement of one bar within a probe group."""

    arm: ArmSpec
    group_index: int
    position: float
    color: str


class BarGeometry(TypedDict):
    """Shared bar layout for one probe group, in group-index-relative units."""

    bar_width: float
    arm_offset: dict[str, float]
    divider_offsets: list[float]
    encoder_centre_offset: dict[str, float]


class EncoderBarGeometry(TypedDict):
    """Bar layout for one augmentation group, in group-index-relative units."""

    bar_width: float
    encoder_offset: dict[str, float]


# Axes-fraction y of the encoder names written under each bar group, the wrap
# width of those names, and the tick-label padding that clears two name lines.
_ENCODER_LABEL_Y: float = -0.03
_ENCODER_WRAP_WIDTH: int = 14
_TICK_WRAP_WIDTH: int = 12
_GROUP_TICK_PAD: float = 26.0
_LEGEND_COLUMNS: int = 3

# Total x-width one probe group's bars are fanned across.
_GROUP_WIDTH: float = 0.8

# Extra spacing at each encoder sub-group boundary, in units of one bar's width -
# makes the split between encoders read as a gap, not only the dashed divider.
_SUBGROUP_GAP_BAR_WIDTHS: float = 1.0


def _load_config(config_path: Path) -> dict[str, Any]:
    """Loads a workflow YAML config into a plain resolved dict."""
    return cast(
        dict[str, Any],
        OmegaConf.to_container(OmegaConf.load(config_path), resolve=True),
    )


def restrict_to_augmentations(
    config: dict[str, Any], augmentations: Sequence[str] | None
) -> dict[str, Any]:
    """Restricts a config's comparison arms to a subset of augmentation regimes.

    Args:
        config: The resolved augmentation-sweep workflow config.
        augmentations: Augmentation keys to keep, or None to keep all of them.

    Returns:
        `config` unchanged if `augmentations` is None; otherwise a shallow copy
        with `comparison_arms` and `comparison_augmentation_order` filtered down
        to that subset. Every other function reads only these two keys plus
        `comparison_encoder_order`, so the filtered config drives the rest of the
        module without further changes.

    Raises:
        ValueError: If a requested augmentation is absent from
            `comparison_augmentation_order`.
    """
    if augmentations is None:
        return config
    augmentation_order = cast("list[str]", config["comparison_augmentation_order"])
    unknown = sorted(set(augmentations) - set(augmentation_order))
    if unknown:
        raise ValueError(
            f"unknown augmentation regime(s) {unknown}; known: {augmentation_order}"
        )
    keep = set(augmentations)
    arms = cast("dict[str, dict[str, str]]", config["comparison_arms"])
    return {
        **config,
        "comparison_augmentation_order": [
            augmentation for augmentation in augmentation_order if augmentation in keep
        ],
        "comparison_arms": {
            aug_point: entry
            for aug_point, entry in arms.items()
            if entry["augmentation"] in keep
        },
    }


def select_probe_metrics(probes: str) -> tuple[tuple[str, str], ...]:
    """Resolves a `--probes` CLI choice to the `PROBE_METRICS` entries to draw.

    Args:
        probes: "linear", "mlp", or "both".

    Returns:
        `PROBE_METRICS` unchanged for "both"; a single-entry subset otherwise.
    """
    if probes == "both":
        return PROBE_METRICS
    return (_PROBE_METRIC_BY_KEY[probes],)


def ordered_arms(config: dict[str, Any]) -> list[ArmSpec]:
    """Returns the comparison arms in draw order.

    Args:
        config: The resolved augmentation-sweep workflow config.

    Returns:
        One ArmSpec per `comparison_arms` entry, ordered by
        `comparison_encoder_order` then `comparison_augmentation_order`.

    Raises:
        ValueError: If an arm names an encoder or augmentation absent from the
            corresponding order list.
    """
    arms = cast("dict[str, dict[str, str]]", config["comparison_arms"])
    encoder_order = cast("list[str]", config["comparison_encoder_order"])
    augmentation_order = cast("list[str]", config["comparison_augmentation_order"])

    by_key: dict[tuple[int, int], ArmSpec] = {}
    for aug_point, entry in arms.items():
        encoder = entry["encoder"]
        augmentation = entry["augmentation"]
        rank = (encoder_order.index(encoder), augmentation_order.index(augmentation))
        by_key[rank] = ArmSpec(
            aug_point=aug_point, encoder=encoder, augmentation=augmentation
        )
    return [by_key[rank] for rank in sorted(by_key)]


def _bar_geometry(config: dict[str, Any]) -> BarGeometry:
    """Lays out one probe group's bars and encoder-boundary dividers.

    Bars within one encoder sub-group are evenly spaced; an extra gap the width
    of one bar separates adjacent encoder sub-groups. The whole layout is centred
    on the group's x position (offset 0).

    Args:
        config: The resolved augmentation-sweep workflow config.

    Returns:
        The geometry shared by `bar_layout`, `divider_positions` and
        `_annotate_encoders`.
    """
    arms = ordered_arms(config)
    boundaries = sum(
        1
        for previous, current in zip(arms, arms[1:])
        if previous["encoder"] != current["encoder"]
    )
    bar_width = _GROUP_WIDTH / (len(arms) + boundaries * _SUBGROUP_GAP_BAR_WIDTHS)
    gap = bar_width * _SUBGROUP_GAP_BAR_WIDTHS

    left_edges: list[float] = []
    divider_midpoints: list[float] = []
    cursor = 0.0
    for index, arm in enumerate(arms):
        if index > 0 and arm["encoder"] != arms[index - 1]["encoder"]:
            divider_midpoints.append(cursor + gap / 2)
            cursor += gap
        left_edges.append(cursor)
        cursor += bar_width

    span_centre = (left_edges[0] + left_edges[-1] + bar_width) / 2
    arm_offset = {
        arm["aug_point"]: left_edge + bar_width / 2 - span_centre
        for arm, left_edge in zip(arms, left_edges, strict=True)
    }
    grouped_offsets: dict[str, list[float]] = {}
    for arm in arms:
        grouped_offsets.setdefault(arm["encoder"], []).append(
            arm_offset[arm["aug_point"]]
        )

    return BarGeometry(
        bar_width=bar_width,
        arm_offset=arm_offset,
        divider_offsets=[midpoint - span_centre for midpoint in divider_midpoints],
        encoder_centre_offset={
            encoder: sum(offsets) / len(offsets)
            for encoder, offsets in grouped_offsets.items()
        },
    )


def bar_layout(
    config: dict[str, Any],
    probe_metrics: Sequence[tuple[str, str]] = PROBE_METRICS,
) -> list[BarSpec]:
    """Computes every bar's x position and colour for every probe group.

    Args:
        config: The resolved augmentation-sweep workflow config.
        probe_metrics: The probe metrics to draw, one group each.

    Returns:
        One BarSpec per (probe group, arm), fanned symmetrically around each
        integer group centre.
    """
    arms = ordered_arms(config)
    geometry = _bar_geometry(config)
    return [
        BarSpec(
            arm=arm,
            group_index=group_index,
            position=group_index + geometry["arm_offset"][arm["aug_point"]],
            color=augmentation_hue(arm["augmentation"]),
        )
        for group_index in range(len(probe_metrics))
        for arm in arms
    ]


def divider_positions(
    config: dict[str, Any],
    probe_metrics: Sequence[tuple[str, str]] = PROBE_METRICS,
) -> list[float]:
    """Returns the x of each dashed line between adjacent encoder sub-groups.

    Args:
        config: The resolved augmentation-sweep workflow config.
        probe_metrics: The probe metrics being drawn, one group each.

    Returns:
        One x per (probe group, encoder boundary), at the midpoint of that
        boundary's gap.
    """
    geometry = _bar_geometry(config)
    return [
        group_index + offset
        for group_index in range(len(probe_metrics))
        for offset in geometry["divider_offsets"]
    ]


def _encoder_bar_geometry(config: dict[str, Any]) -> EncoderBarGeometry:
    """Lays out one augmentation group's encoder bars, centred on offset 0.

    Args:
        config: The resolved augmentation-sweep workflow config.

    Returns:
        The geometry shared by `bar_layout_by_encoder`.
    """
    encoder_order = cast("list[str]", config["comparison_encoder_order"])
    bar_width = _GROUP_WIDTH / len(encoder_order)
    return EncoderBarGeometry(
        bar_width=bar_width,
        encoder_offset={
            encoder: (index + 0.5) * bar_width - _GROUP_WIDTH / 2
            for index, encoder in enumerate(encoder_order)
        },
    )


def bar_layout_by_encoder(config: dict[str, Any]) -> list[BarSpec]:
    """Computes every bar's x position and colour, grouped by augmentation regime.

    Args:
        config: The resolved augmentation-sweep workflow config.

    Returns:
        One BarSpec per (augmentation, encoder) pair that has a comparison arm,
        fanned symmetrically around each integer group centre and coloured by
        encoder architecture. A pair without an arm leaves its slot empty.
    """
    arm_by_key = {
        (arm["encoder"], arm["augmentation"]): arm for arm in ordered_arms(config)
    }
    encoder_order = cast("list[str]", config["comparison_encoder_order"])
    augmentation_order = cast("list[str]", config["comparison_augmentation_order"])
    offset = _encoder_bar_geometry(config)["encoder_offset"]
    return [
        BarSpec(
            arm=arm_by_key[(encoder, augmentation)],
            group_index=group_index,
            position=group_index + offset[encoder],
            color=hue_for(encoder),
        )
        for group_index, augmentation in enumerate(augmentation_order)
        for encoder in encoder_order
        if (encoder, augmentation) in arm_by_key
    ]


def divider_positions_by_encoder(config: dict[str, Any]) -> list[float]:
    """Returns the x of each dashed line between adjacent augmentation groups.

    Args:
        config: The resolved augmentation-sweep workflow config.

    Returns:
        One x at the midpoint between each pair of adjacent group centres.
    """
    augmentation_order = cast("list[str]", config["comparison_augmentation_order"])
    return [index + 0.5 for index in range(len(augmentation_order) - 1)]


def collect_results(
    config: dict[str, Any],
    pretrain_root: Path,
    probe_metrics: Sequence[tuple[str, str]] = PROBE_METRICS,
) -> list[ArmResult]:
    """Aggregates every comparison arm's converged-probe accuracy across seeds.

    Args:
        config: The resolved augmentation-sweep workflow config.
        pretrain_root: Root of the pretrain outputs holding each run's converged-probe report.
        probe_metrics: The probe metrics to aggregate.

    Returns:
        One ArmResult per (arm, probe).
    """
    seeds = [cast("int", config["pretrain_seed"])]

    results: list[ArmResult] = []
    for arm in ordered_arms(config):
        per_probe: dict[str, list[float]] = {base: [] for base, _ in probe_metrics}
        for seed in seeds:
            report_path = converged_probe_path(pretrain_root, arm["aug_point"], seed)
            for metric_base, _ in probe_metrics:
                probe = cast(
                    Literal["linear", "mlp"], metric_base.removeprefix("val/acc_probe_")
                )
                per_probe[metric_base].append(
                    read_converged_probe_accuracy(report_path, probe)
                )

        for metric_base, probe_label in probe_metrics:
            values = np.array(per_probe[metric_base], dtype=float)
            if values.size == 0:
                continue
            results.append(
                ArmResult(
                    aug_point=arm["aug_point"],
                    encoder=arm["encoder"],
                    augmentation=arm["augmentation"],
                    probe=probe_label,
                    mean=float(values.mean()),
                    std=float(values.std()) if values.size > 1 else 0.0,
                    num_seeds=int(values.size),
                )
            )
    return results


def _encoder_labels(config: dict[str, Any], label_style: LabelStyle) -> dict[str, str]:
    """Maps each encoder key to its display name for the current style."""
    encoder_order = cast("list[str]", config["comparison_encoder_order"])
    return resolve_labels(encoder_order, label_style, "architecture")


def plot_bars(
    results: list[ArmResult],
    config: dict[str, Any],
    output_path: Path,
    label_style: LabelStyle = LabelStyle.CONFIG,
    probe_metrics: Sequence[tuple[str, str]] = PROBE_METRICS,
) -> None:
    """Draws the grouped probe-accuracy bar chart and saves a PDF and a PNG.

    Args:
        results: One ArmResult per (arm, probe).
        config: The resolved augmentation-sweep workflow config.
        output_path: Output path; its suffix is replaced by `.pdf` and `.png`.
        label_style: Whether labels use raw config keys or publication names.
        probe_metrics: The probe metrics to draw, one group each.
    """
    stats = {(row["aug_point"], row["probe"]): row for row in results}
    specs = bar_layout(config, probe_metrics)
    geometry = _bar_geometry(config)
    bar_width = geometry["bar_width"]
    probe_labels = [label for _, label in probe_metrics]
    augmentation_order = cast("list[str]", config["comparison_augmentation_order"])
    encoder_labels = _encoder_labels(config, label_style)

    top = 0.0
    with standard_style():
        fig = plt.figure(figsize=publication_figsize(2), facecolor=SURFACE_COLOR)
        axes = fig.add_subplot(1, 1, 1)
        axes.set_facecolor(SURFACE_COLOR)

        for spec in specs:
            row = stats.get(
                (spec["arm"]["aug_point"], probe_labels[spec["group_index"]])
            )
            if row is None:
                continue
            mean = row["mean"]
            std = row["std"]
            axes.bar(
                spec["position"],
                mean,
                bar_width,
                yerr=std if std > 0 else None,
                color=spec["color"],
                edgecolor=SURFACE_COLOR,
                linewidth=0.6,
                ecolor=SECONDARY_INK,
                capsize=2,
            )
            axes.text(
                spec["position"],
                mean + std + 0.012,
                f"{mean:.3f}",
                ha="center",
                va="bottom",
                rotation=90,
                fontsize=plt.rcParams["legend.fontsize"],
                color=SECONDARY_INK,
            )
            top = max(top, mean + std)

        for position in divider_positions(config, probe_metrics):
            axes.plot(
                [position, position],
                [0.0, top + 0.14],
                linestyle="--",
                color=SECONDARY_INK,
                linewidth=1.0,
                zorder=1,
            )

        _annotate_encoders(
            axes,
            encoder_labels,
            geometry["encoder_centre_offset"],
            len(probe_metrics),
        )

        axes.set_xticks(range(len(probe_labels)))
        axes.set_xticklabels(probe_labels, color=PRIMARY_INK)
        axes.tick_params(axis="x", pad=_GROUP_TICK_PAD)
        axes.set_ylabel("Accuracy", color=PRIMARY_INK)
        axes.set_ylim(0.0, top + 0.14)
        axes.set_axisbelow(True)
        axes.grid(True, axis="y", color=GRID_COLOR, linewidth=0.8)
        axes.tick_params(colors=SECONDARY_INK)

        handles = [
            Patch(
                facecolor=augmentation_hue(augmentation),
                label=variant_label(augmentation, label_style),
            )
            for augmentation in augmentation_order
        ]
        add_bottom_legend(
            fig, handles, num_columns=_LEGEND_COLUMNS, title="Augmentation"
        )
        save_figure(fig, output_path)
        plt.close(fig)


def plot_bars_by_encoder(
    results: list[ArmResult],
    config: dict[str, Any],
    output_path: Path,
    label_style: LabelStyle = LabelStyle.CONFIG,
    probe_metric: tuple[str, str] = PROBE_METRICS[0],
) -> None:
    """Draws the augmentation-grouped, encoder-coloured probe-accuracy bar chart.

    Args:
        results: One ArmResult per (arm, probe), filtered to `probe_metric`.
        config: The resolved augmentation-sweep workflow config.
        output_path: Output path; its suffix is replaced by `.pdf` and `.png`.
        label_style: Whether labels use raw config keys or publication names.
        probe_metric: The single probe metric to draw.
    """
    probe_label = probe_metric[1]
    stats = {row["aug_point"]: row for row in results if row["probe"] == probe_label}
    specs = bar_layout_by_encoder(config)
    bar_width = _encoder_bar_geometry(config)["bar_width"]
    augmentation_order = cast("list[str]", config["comparison_augmentation_order"])
    encoder_order = cast("list[str]", config["comparison_encoder_order"])
    encoder_labels = _encoder_labels(config, label_style)

    top = 0.0
    with standard_style():
        fig = plt.figure(figsize=publication_figsize(2), facecolor=SURFACE_COLOR)
        axes = fig.add_subplot(1, 1, 1)
        axes.set_facecolor(SURFACE_COLOR)

        for spec in specs:
            row = stats.get(spec["arm"]["aug_point"])
            if row is None:
                continue
            mean = row["mean"]
            std = row["std"]
            axes.bar(
                spec["position"],
                mean,
                bar_width,
                yerr=std if std > 0 else None,
                color=spec["color"],
                edgecolor=SURFACE_COLOR,
                linewidth=0.6,
                ecolor=SECONDARY_INK,
                capsize=2,
            )
            axes.text(
                spec["position"],
                mean + std + 0.012,
                f"{mean:.3f}",
                ha="center",
                va="bottom",
                rotation=90,
                fontsize=plt.rcParams["legend.fontsize"],
                color=SECONDARY_INK,
            )
            top = max(top, mean + std)

        for position in divider_positions_by_encoder(config):
            axes.plot(
                [position, position],
                [0.0, top + 0.14],
                linestyle="--",
                color=SECONDARY_INK,
                linewidth=1.0,
                zorder=1,
            )

        axes.set_xticks(range(len(augmentation_order)))
        axes.set_xticklabels(
            [
                textwrap.fill(
                    variant_label(augmentation, label_style), _TICK_WRAP_WIDTH
                )
                for augmentation in augmentation_order
            ],
            color=PRIMARY_INK,
        )
        axes.set_ylabel(probe_accuracy_ylabel([probe_label]), color=PRIMARY_INK)
        axes.set_ylim(0.0, top + 0.14)
        axes.set_axisbelow(True)
        axes.grid(True, axis="y", color=GRID_COLOR, linewidth=0.8)
        axes.tick_params(colors=SECONDARY_INK)

        handles = [
            Patch(facecolor=hue_for(encoder), label=encoder_labels[encoder])
            for encoder in encoder_order
        ]
        add_bottom_legend(
            fig, handles, num_columns=_LEGEND_COLUMNS, title="Architecture"
        )
        save_figure(fig, output_path)
        plt.close(fig)


def _annotate_encoders(
    axes: Axes,
    encoder_labels: dict[str, str],
    encoder_centre_offset: dict[str, float],
    num_groups: int,
) -> None:
    """Writes each encoder's name centred under its bars in every probe group.

    Args:
        axes: The axes to annotate.
        encoder_labels: Display name per encoder key.
        encoder_centre_offset: Each encoder's bar-centre offset within a group.
        num_groups: Number of probe groups.
    """
    for group_index in range(num_groups):
        for encoder, centre in encoder_centre_offset.items():
            label = encoder_labels[encoder]
            axes.text(
                group_index + centre,
                _ENCODER_LABEL_Y,
                textwrap.fill(label, _ENCODER_WRAP_WIDTH),
                transform=axes.get_xaxis_transform(),
                ha="center",
                va="top",
                fontsize=plt.rcParams["legend.fontsize"],
                color=SECONDARY_INK,
            )


def _write_csv(results: list[ArmResult], output_path: Path) -> None:
    """Writes the matching CSV of plotted values next to a figure path."""
    pd.DataFrame.from_records(cast("list[dict[str, Any]]", results)).to_csv(
        output_path.with_suffix(".csv"), index=False
    )


def _require_single_probe_for_group_by_encoder(
    group_by: str, probe_metrics: Sequence[tuple[str, str]]
) -> None:
    """Validates that `--group-by encoder` is paired with a single probe metric.

    Args:
        group_by: The `--group-by` CLI choice.
        probe_metrics: The probe metrics selected by `--probes`.

    Raises:
        ValueError: If `group_by` is "encoder" and `probe_metrics` has more than
            one entry.
    """
    if group_by == "encoder" and len(probe_metrics) != 1:
        raise ValueError(
            "--group-by encoder draws one probe per chart; pass --probes linear "
            "or --probes mlp, not both"
        )


def main() -> None:
    """CLI entry point: reads probe accuracies and writes the bar chart(s) plus CSV."""
    parser = argparse.ArgumentParser(
        description="Bar chart of augmentation-sweep probe accuracy per arm."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--pretrain-root",
        type=Path,
        required=True,
        help="Pretrain output root holding each run's converged_probe.json.",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--publication-output",
        type=Path,
        default=None,
        help="Where to write the publication-labelled chart.",
    )
    parser.add_argument(
        "--label-style",
        type=str,
        default="config",
        choices=("config", "publication", "both"),
        help="Labels: raw config keys, publication names, or one figure of each.",
    )
    parser.add_argument(
        "--augmentations",
        type=str,
        nargs="+",
        default=None,
        help="Restrict the chart to these augmentation regimes (default: all).",
    )
    parser.add_argument(
        "--probes",
        type=str,
        default="both",
        choices=("linear", "mlp", "both"),
        help="Restrict the chart to one probe type, or draw both as separate groups.",
    )
    parser.add_argument(
        "--group-by",
        type=str,
        default="augmentation",
        choices=("augmentation", "encoder"),
        help=(
            "Outer x-axis group: probe-type groups coloured by augmentation "
            "regime, or augmentation-regime groups coloured by encoder."
        ),
    )
    args = parser.parse_args()

    try:
        renders = render_targets(args.label_style, args.output, args.publication_output)
    except ValueError as error:
        parser.error(str(error))

    config = _load_config(args.config)
    try:
        config = restrict_to_augmentations(config, args.augmentations)
    except ValueError as error:
        parser.error(str(error))
    probe_metrics = select_probe_metrics(args.probes)
    try:
        _require_single_probe_for_group_by_encoder(args.group_by, probe_metrics)
    except ValueError as error:
        parser.error(str(error))
    results = collect_results(config, args.pretrain_root, probe_metrics)
    if not results:
        raise RuntimeError("No converged-probe results found for any augmentation arm")

    for style, path in renders:
        if args.group_by == "encoder":
            plot_bars_by_encoder(results, config, path, style, probe_metrics[0])
        else:
            plot_bars(results, config, path, style, probe_metrics)
    _write_csv(results, args.output)


if __name__ == "__main__":
    main()
