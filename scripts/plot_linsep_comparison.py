"""Bar chart of frozen-encoder probe accuracy across the linsep_comparison arms.

Pass --primary-output to also write a less-crowded chart that collapses each
--primary-collapse family (default: ssfm, omnijet) to its single best arm by MLP-probe
accuracy; both LeJEPA arms are always kept. Pass --family-plot (repeatable) with
--family-output-dir to also write one chart per family holding only that family's arms.

Examples:
    scripts/plot_linsep_comparison.py --pretrain-root <root> --output /tmp/linsep.png
    scripts/plot_linsep_comparison.py --pretrain-root <root> --output /tmp/all.png \
        --primary-output /tmp/primary.png --primary-collapse ssfm --primary-collapse omnijet
    scripts/plot_linsep_comparison.py --pretrain-root <root> --output /tmp/all.png \
        --family-output-dir /tmp/families --family-plot ssfm --family-plot omnijet
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Literal, TypedDict, cast

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from omegaconf import OmegaConf

from lijepa.plotting import (
    GRID_COLOR,
    PRIMARY_INK,
    SECONDARY_INK,
    SURFACE_COLOR,
    LabelStyle,
    add_bottom_legend,
    publication_figsize,
    standard_style,
    render_targets,
    resolve_labels,
    save_figure,
    shaded_hues,
)
from lijepa.ssl.converged_probe_report import (
    converged_probe_path,
    read_converged_probe_accuracy,
)

_LEGEND_COLUMNS = 4

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = REPO_ROOT / "workflow/config/linsep_comparison.yaml"

# Metric base name -> x-axis group label.
PROBE_METRICS: tuple[tuple[str, str], ...] = (
    ("val/acc_probe_linear", "Linear probe"),
    ("val/acc_probe_mlp", "MLP probe"),
)

# Method-name prefix -> family key, for the CSV `family` column and the
# --primary-collapse grouping. The colour of a bar comes from its plot entity,
# not its family (see `method_colors`).
_FAMILY_KEYS: tuple[str, ...] = ("ssfm", "omnijet", "lejepa", "rino")


class MethodResult(TypedDict):
    """One arm's aggregated probe accuracy for one probe type."""

    method: str
    family: str
    probe: str
    mean: float
    std: float
    num_seeds: int


def _load_config(config_path: Path) -> dict[str, object]:
    """Loads a workflow YAML config into a plain resolved dict."""
    return cast(
        dict[str, object],
        OmegaConf.to_container(OmegaConf.load(config_path), resolve=True),
    )


def family_of(method: str) -> str:
    """Returns the family key for a method name.

    Args:
        method: A key of the workflow config's `methods` block.

    Returns:
        The family key ("ssfm", "omnijet", "lejepa", "rino").

    Raises:
        ValueError: If the method name matches no known family prefix.
    """
    for key in _FAMILY_KEYS:
        if method.startswith(key):
            return key
    raise ValueError(f"method {method!r} matches no known family prefix")


def collect_results(
    config: dict[str, object], pretrain_root: Path
) -> list[MethodResult]:
    """Aggregates every arm's converged-probe accuracy across seeds.

    Args:
        config: The resolved linsep_comparison workflow config.
        pretrain_root: Root of the pretrain outputs holding each run's converged-probe report.

    Returns:
        One MethodResult per (method, probe).
    """
    seeds = cast("list[int]", config["seeds"])
    methods = cast("dict[str, str]", config["methods"])

    results: list[MethodResult] = []
    for method, run_name in methods.items():
        per_probe: dict[str, list[float]] = {base: [] for base, _ in PROBE_METRICS}
        for seed in seeds:
            report_path = converged_probe_path(pretrain_root, run_name, seed)
            for metric_base, _ in PROBE_METRICS:
                probe = cast(
                    Literal["linear", "mlp"], metric_base.removeprefix("val/acc_probe_")
                )
                per_probe[metric_base].append(
                    read_converged_probe_accuracy(report_path, probe)
                )

        for metric_base, probe_label in PROBE_METRICS:
            values = np.array(per_probe[metric_base], dtype=float)
            if values.size == 0:
                continue
            results.append(
                MethodResult(
                    method=method,
                    family=family_of(method),
                    probe=probe_label,
                    mean=float(values.mean()),
                    std=float(values.std()) if values.size > 1 else 0.0,
                    num_seeds=int(values.size),
                )
            )
    return results


def method_colors(methods: list[str]) -> dict[str, str]:
    """Assigns each method its plot entity's hue, shading arms that share an entity.

    Args:
        methods: Method names in the workflow config's declared order.

    Returns:
        A mapping from method name to an "#rrggbb" hex color.
    """
    return shaded_hues(methods)


def collapse_families(
    results: list[MethodResult],
    methods: list[str],
    families_to_collapse: set[str],
) -> tuple[list[MethodResult], list[str]]:
    """Drops all but the best arm of each named family (best = highest MLP-probe mean).

    Args:
        results: One MethodResult per (method, probe).
        methods: Method names in the workflow config's declared order.
        families_to_collapse: Family keys to reduce to a single representative
            arm. "lejepa" is always kept in full.

    Returns:
        The filtered (results, methods), preserving the input order.
    """
    families_to_collapse = families_to_collapse - {"lejepa"}
    mlp_mean = {
        row["method"]: row["mean"] for row in results if row["probe"] == "MLP probe"
    }
    members: dict[str, list[str]] = {}
    for method in methods:
        members.setdefault(family_of(method), []).append(method)

    keep: set[str] = set()
    for family, family_methods in members.items():
        if family in families_to_collapse and len(family_methods) > 1:
            keep.add(max(family_methods, key=lambda m: mlp_mean.get(m, -1.0)))
        else:
            keep.update(family_methods)

    kept_methods = [method for method in methods if method in keep]
    kept_results = [row for row in results if row["method"] in keep]
    return kept_results, kept_methods


def select_family(
    results: list[MethodResult], methods: list[str], family: str
) -> tuple[list[MethodResult], list[str]]:
    """Keeps only the arms of one family.

    Args:
        results: One MethodResult per (method, probe).
        methods: Method names in the workflow config's declared order.
        family: Family key to keep.

    Returns:
        The filtered (results, methods), preserving the input order.
    """
    kept_methods = [method for method in methods if family_of(method) == family]
    kept_results = [row for row in results if row["method"] in kept_methods]
    return kept_results, kept_methods


def plot_bars(
    results: list[MethodResult],
    methods: list[str],
    output_path: Path,
    label_style: LabelStyle = LabelStyle.CONFIG,
) -> None:
    """Draws the grouped probe-accuracy bar chart and saves a PDF and a PNG.

    Args:
        results: One MethodResult per (method, probe).
        methods: Method names in the workflow config's declared order.
        output_path: Output path; its suffix is replaced by `.pdf` and `.png`.
        label_style: Whether legend labels use raw config keys or publication
            names.
    """
    colors = method_colors(methods)
    probe_labels = [label for _, label in PROBE_METRICS]
    stats = {(row["method"], row["probe"]): row for row in results}
    present = [
        method for method in methods if any(method == row["method"] for row in results)
    ]
    labels = resolve_labels(present, label_style, "method")
    bar_width = 0.8 / len(present)

    with standard_style():
        fig = plt.figure(figsize=publication_figsize(2), facecolor=SURFACE_COLOR)
        axes = fig.add_subplot(1, 1, 1)
        axes.set_facecolor(SURFACE_COLOR)

        top = 0.0
        for group_index, probe_label in enumerate(probe_labels):
            for method_index, method in enumerate(present):
                row = stats.get((method, probe_label))
                if row is None:
                    continue
                mean = row["mean"]
                std = row["std"]
                offset = (method_index - (len(present) - 1) / 2) * bar_width
                position = group_index + offset
                axes.bar(
                    position,
                    mean,
                    bar_width,
                    yerr=std if std > 0 else None,
                    color=colors[method],
                    edgecolor=SURFACE_COLOR,
                    linewidth=0.6,
                    ecolor=SECONDARY_INK,
                    capsize=2,
                )
                axes.text(
                    position,
                    mean + std + 0.012,
                    f"{mean:.3f}",
                    ha="center",
                    va="bottom",
                    rotation=90,
                    fontsize=plt.rcParams["legend.fontsize"],
                    color=SECONDARY_INK,
                )
                top = max(top, mean + std)

        axes.set_xticks(range(len(probe_labels)))
        axes.set_xticklabels(probe_labels, color=PRIMARY_INK)
        axes.set_ylabel("Accuracy", color=PRIMARY_INK)
        axes.set_ylim(0.0, top + 0.14)
        axes.set_axisbelow(True)
        axes.grid(True, axis="y", color=GRID_COLOR, linewidth=0.8)
        axes.tick_params(colors=SECONDARY_INK)

        handles = [
            Patch(facecolor=colors[method], label=labels[method]) for method in present
        ]
        add_bottom_legend(
            fig, handles, num_columns=_LEGEND_COLUMNS, title="Pretraining method"
        )
        save_figure(fig, output_path)
        plt.close(fig)


def _write_plot(
    results: list[MethodResult],
    methods: list[str],
    output_path: Path,
    label_style: LabelStyle,
) -> None:
    """Draws the bar chart in one label style."""
    plot_bars(results, methods, output_path, label_style)


def _write_csv(results: list[MethodResult], output_path: Path) -> None:
    """Writes the matching CSV of plotted values next to a figure path."""
    pd.DataFrame.from_records(cast("list[dict[str, object]]", results)).to_csv(
        output_path.with_suffix(".csv"), index=False
    )


def _write_family(
    results: list[MethodResult],
    methods: list[str],
    family: str,
    output_dir: Path,
    label_style: str,
) -> None:
    """Draws one family's chart(s) and CSV into the output directory."""
    family_results, family_methods = select_family(results, methods, family)
    if not family_results:
        raise RuntimeError(f"No converged-probe results found for family {family!r}")
    config_path = output_dir / f"probe_accuracy_{family}.png"
    publication_path = output_dir / f"probe_accuracy_{family}_publication.png"
    for style, path in render_targets(label_style, config_path, publication_path):
        _write_plot(family_results, family_methods, path, style)
    _write_csv(family_results, config_path)


def main() -> None:
    """CLI entry point: reads probe accuracies and writes the bar chart(s) plus CSV(s)."""
    parser = argparse.ArgumentParser(
        description="Bar chart of frozen-encoder probe accuracy per linsep arm."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--pretrain-root",
        type=Path,
        required=True,
        help="Pretrain output root holding each run's converged_probe.json.",
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="Complete chart, one bar per arm."
    )
    parser.add_argument(
        "--primary-output",
        type=Path,
        default=None,
        help=(
            "If given, also write a less-crowded chart here that collapses each "
            "--primary-collapse family to its single best arm."
        ),
    )
    parser.add_argument(
        "--primary-collapse",
        action="append",
        default=None,
        metavar="FAMILY",
        help=(
            "Family key to reduce to its best arm in the --primary-output chart "
            "(repeatable; defaults to 'ssfm' and 'omnijet'). Never collapses 'lejepa'."
        ),
    )
    parser.add_argument(
        "--label-style",
        type=str,
        default="config",
        choices=("config", "publication", "both"),
        help="Legend labels: raw config keys, publication names, or one figure of each.",
    )
    parser.add_argument(
        "--publication-output",
        type=Path,
        default=None,
        help="Where to write the publication-labelled complete chart.",
    )
    parser.add_argument(
        "--primary-publication-output",
        type=Path,
        default=None,
        help="Where to write the publication-labelled primary chart.",
    )
    parser.add_argument(
        "--family-plot",
        action="append",
        default=None,
        metavar="FAMILY",
        choices=_FAMILY_KEYS,
        help=(
            "Family key to also draw on its own chart holding only that family's arms "
            "(repeatable). Needs --family-output-dir."
        ),
    )
    parser.add_argument(
        "--family-output-dir",
        type=Path,
        default=None,
        help=(
            "Directory for the per-family charts: probe_accuracy_<family>.png, "
            "probe_accuracy_<family>_publication.png and probe_accuracy_<family>.csv."
        ),
    )
    args = parser.parse_args()
    if args.family_plot and args.family_output_dir is None:
        parser.error("--family-plot needs --family-output-dir")

    try:
        renders = render_targets(args.label_style, args.output, args.publication_output)
        primary_renders = (
            render_targets(
                args.label_style,
                args.primary_output,
                args.primary_publication_output,
            )
            if args.primary_output is not None
            else []
        )
    except ValueError as error:
        parser.error(str(error))

    config = _load_config(args.config)
    results = collect_results(config, args.pretrain_root)
    if not results:
        raise RuntimeError(
            "No converged-probe results found for any linsep_comparison arm"
        )

    methods = list(cast("dict[str, object]", config["methods"]))
    for style, path in renders:
        _write_plot(results, methods, path, style)
    _write_csv(results, args.output)

    if args.primary_output is not None:
        collapse = set(args.primary_collapse or ["ssfm", "omnijet"])
        primary_results, primary_methods = collapse_families(results, methods, collapse)
        for style, path in primary_renders:
            _write_plot(primary_results, primary_methods, path, style)
        _write_csv(primary_results, args.primary_output)

    for family in args.family_plot or []:
        _write_family(
            results, methods, family, args.family_output_dir, args.label_style
        )


if __name__ == "__main__":
    main()
