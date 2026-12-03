"""Plot a downstream metric vs. training-sample count for one SSL finetune-benchmark task.

Reads the run grid of workflow/ssl_finetune_benchmark.smk (see `SslFinetuneBenchmarkLayout`),
reduces each run's metric history to its best value (see `best_metric_value`) and plots one line
per (family, mode). Hue encodes the family (SSL method, or an architecture trained from scratch)
and marker shape the finetune mode. The aggregated numbers are also written next to the figure as
a CSV.
"""

import argparse
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, TypeAlias, TypedDict, cast

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.legend import Legend
from matplotlib.lines import Line2D
from omegaconf import OmegaConf

from lijepa.plotting import (
    FINETUNED_PANEL_TITLE,
    FROZEN_PANEL_TITLE,
    GRID_COLOR,
    PRIMARY_INK,
    SECONDARY_INK,
    SURFACE_COLOR,
    LabelStyle,
    add_right_legend,
    standard_style,
    hue_for,
    is_scratch_key,
    method_and_model_label,
    mode_label,
    publication_figsize,
    render_targets,
    save_figure,
)

LineStyle: TypeAlias = Literal["-", "--"]

# Finetune mode -> marker, fixed so a shape means the same mode in every plot.
_MODE_MARKERS: dict[str, str] = {
    "scratch": "o",
    "finetune": "s",
    "frozen_backbone_and_pooling": "D",
}

MetricMode: TypeAlias = Literal["max", "min"]

_FROZEN_MODE = "frozen_backbone_and_pooling"
_SCRATCH_MODE = "scratch"
# Figure size relative to the house-style size: the legend sits in a column to the right of the
# panels, so the panels keep the width they would have without it; the height holds the tallest
# legend (every series plus the finetune-mode markers).
_LEGEND_WIDTH_FACTOR = 1.4
_LEGEND_HEIGHT_FACTOR = 1.25
PanelMode: TypeAlias = Literal["split", "combined"]
_X_LABEL = "Number of training samples"

_METRIC_AXIS_LABELS: dict[str, str] = {
    "val/acc": "Validation accuracy",
    "val/sic": "Validation SIC",
}


def metric_axis_label(metric_name: str, style: LabelStyle) -> str:
    """Y-axis label for a logged metric name.

    Args:
        metric_name: Logged metric name, e.g. "val/acc".
        style: Whether to use the raw metric name or a display name.

    Returns:
        The raw name for the config style, otherwise its display name when one is registered.
    """
    if style is LabelStyle.CONFIG:
        return metric_name
    return _METRIC_AXIS_LABELS.get(metric_name, metric_name)


class TaskGrid(TypedDict):
    """The per-task plotting parameters of one `tasks:` entry."""

    data_sizes: list[int]
    metric_name: str
    metric_mode: MetricMode
    y_min: float | None


class RunSpec(TypedDict):
    """One expected run, and how it is encoded in the figure.

    `family` picks the color hue and `mode` the marker. `run_key` is the directory
    component the workflow wrote this run under: the method for pretrained cells and
    the architecture for scratch cells.
    """

    family: str
    mode: str
    run_key: str
    size: int
    seed: int


class RunResult(TypedDict):
    """One run's best validation metric value."""

    family: str
    mode: str
    size: int
    seed: int
    best_value: float


class SslFinetuneBenchmarkLayout:
    """Run grid of workflow/ssl_finetune_benchmark.smk: which runs exist, and where each one logs.

    One family per SSL method plus one `scratch_<architecture>` family per
    architecture, and a `"finetune"` segment between the run key and the mode in
    every run's path. Scratch runs are keyed by the architecture, so methods sharing
    an architecture compare against the same scratch family and read the same
    scratch directories.
    """

    def __init__(
        self,
        config_path: Path,
        finetune_root: Path,
        method_names: Sequence[str] | None = None,
    ) -> None:
        """Loads the layout from a workflow config.

        Args:
            config_path: Path to workflow/config/ssl_finetune_benchmark.yaml.
            finetune_root: `finetune_root` of workflow/config/finetune_root.yaml, the
                root of every run directory.
            method_names: Methods to plot, in plotting order. None plots every
                method of the config.

        Raises:
            ValueError: If a requested method is not in the config.
        """
        self.finetune_root = finetune_root
        self._config = cast(
            dict[str, object],
            OmegaConf.to_container(OmegaConf.load(config_path), resolve=True),
        )
        configured = list(cast(dict[str, object], self._config["methods"]))
        requested = configured if method_names is None else list(method_names)
        unknown = [name for name in requested if name not in configured]
        if unknown:
            raise ValueError(
                f"Methods {unknown} are not in {config_path}: {configured}"
            )
        self._selected_methods = requested

    @property
    def family_names(self) -> list[str]:
        """Family names in a fixed order: the selected methods, then their scratch families."""
        scratch_families = dict.fromkeys(
            scratch_family_for(cast(str, method_config["architecture"]))
            for method_config in self._methods.values()
        )
        return [*self._methods, *scratch_families]

    def task_grid(self, task: str) -> TaskGrid:
        """Returns the data sizes and metric convention for one task.

        Args:
            task: Task name, e.g. "jetclass", "cwola", "toptag".

        Returns:
            That task's data_sizes, metric_name, metric_mode and optional y-axis floor.
        """
        task_config = self._task_config(task)
        y_min = task_config.get("plot_y_min")
        return TaskGrid(
            data_sizes=cast(list[int], task_config["data_sizes"]),
            metric_name=cast(str, task_config["metric_name"]),
            metric_mode=cast(MetricMode, task_config["metric_mode"]),
            y_min=float(cast(float, y_min)) if y_min is not None else None,
        )

    def run_specs(self, task: str) -> list[RunSpec]:
        """Enumerates every run the workflow is expected to have produced for `task`.

        Args:
            task: Task name, e.g. "jetclass", "cwola", "toptag".

        Returns:
            One RunSpec per (family, mode, size, seed) in the grid.
        """
        grid = self.task_grid(task)
        method_cells = [
            (method, method, mode)
            for method, method_config in self._methods.items()
            if method in self._task_methods(task)
            for mode in finetune_modes_for(method_config)
            if mode != _SCRATCH_MODE
        ]
        scratch_cells = [
            (scratch_family_for(architecture), architecture, _SCRATCH_MODE)
            for architecture in self._task_architectures(task)
        ]
        return [
            RunSpec(family=family, mode=mode, run_key=run_key, size=size, seed=seed)
            for family, run_key, mode in [*method_cells, *scratch_cells]
            for size in grid["data_sizes"]
            for seed in self._seeds
        ]

    def run_dir(self, task: str, spec: RunSpec) -> Path:
        """Reconstructs one run's CSVLogger directory.

        The CSVLogger is configured via `add_wandb_csv_logger_command`
        (ml_utils/snakemake.py) with a fixed `name="csv_logs"`, so runs write to
        `.../logs/csv_logs/version_N/metrics.csv`.

        Args:
            task: Task name, e.g. "jetclass", "cwola", "toptag".
            spec: The run to locate.

        Returns:
            The run's `.../logs/csv_logs` directory.
        """
        return (
            self.finetune_root
            / task
            / spec["run_key"]
            / "finetune"
            / spec["mode"]
            / f"size{spec['size']}"
            / f"seed{spec['seed']}"
            / "logs"
            / "csv_logs"
        )

    @property
    def _methods(self) -> dict[str, dict[str, object]]:
        """Config entries of the selected methods, in plotting order."""
        configured = cast(dict[str, dict[str, object]], self._config["methods"])
        return {name: configured[name] for name in self._selected_methods}

    @property
    def _seeds(self) -> list[int]:
        """Finetune seeds of the grid."""
        return cast(list[int], self._config["seeds"])

    def _task_config(self, task: str) -> dict[str, object]:
        """The `tasks:` entry of `task`."""
        return cast(dict[str, dict[str, object]], self._config["tasks"])[task]

    def _task_architectures(self, task: str) -> list[str]:
        """Architectures of the methods run on `task`, in method order, each once."""
        return list(
            dict.fromkeys(
                cast(str, method_config["architecture"])
                for method, method_config in self._methods.items()
                if method in self._task_methods(task)
            )
        )

    def _task_methods(self, task: str) -> set[str]:
        """Methods the task has a finetune stack for; a task without `finetune_config_names` runs all."""
        stacks = self._task_config(task).get("finetune_config_names")
        if stacks is None:
            return set(self._methods)
        return set(cast(dict[str, object], stacks))


def finetune_modes_for(method_config: Mapping[str, object]) -> list[str]:
    """Finetune modes run for one method: scratch and finetune, plus frozen_backbone_and_pooling if supported.

    The ssl_finetune_benchmark workflow builds its grid from this function too.

    Args:
        method_config: One entry of the workflow config's `methods` mapping.

    Returns:
        The finetune modes run for that method.
    """
    modes = ["scratch", "finetune"]
    if method_config.get("supports_pooled_finetune", False):
        modes.append("frozen_backbone_and_pooling")
    return modes


def scratch_family_for(architecture: str) -> str:
    """Family key of an architecture's from-scratch series in the SSL finetune benchmark."""
    return f"scratch_{architecture}"


def series_styles(family_names: list[str]) -> dict[str, tuple[str, LineStyle]]:
    """Assigns each family its color and line style.

    The hue is fixed by the family's identity (`hue_for`), so a series keeps its
    appearance no matter which other series are present; from-scratch families are
    dashed.

    Args:
        family_names: Family names in the layout's fixed order.

    Returns:
        A mapping from family to (color, line style).
    """
    return {
        family: (hue_for(family), "--" if is_scratch_key(family) else "-")
        for family in family_names
    }


def find_latest_metrics_csv(run_dir: Path) -> Path | None:
    """Locates the metrics.csv of the newest `version_N` under a run directory.

    A run directory holds several versions when its training rule was launched
    more than once; each launch restarts training under that launch's config and
    Lightning's CSVLogger writes it to a new `version_N`. Only the newest launch
    is the run of record, so earlier versions are never read.

    Args:
        run_dir: The run's `.../logs/csv_logs` directory.

    Returns:
        The metrics.csv of the highest-numbered `version_N`, or None if the
        run directory has no versioned metrics.csv.
    """
    versions = {
        int(path.parent.name.removeprefix("version_")): path
        for path in run_dir.glob("version_*/metrics.csv")
        if path.parent.name.removeprefix("version_").isdigit()
    }
    return versions[max(versions)] if versions else None


def resolve_metric_column(metric_name: str, columns: pd.Index) -> str | None:
    """Resolves a callback-metric name to its actual CSVLogger column name.

    LightningModules here log metrics with `on_step=True, on_epoch=True`
    (e.g. "val/acc"), which makes Lightning's CSVLogger split the metric
    into separate "{metric_name}_step" / "{metric_name}_epoch" columns -
    unlike `trainer.callback_metrics` (used by ModelCheckpoint/EarlyStopping
    and thus by this workflow's `metric_name` config), which keeps the bare
    name. Metrics logged with `on_step=False` (e.g. "val/sic") are not split
    and appear under the bare name in both places.

    Args:
        metric_name: The bare metric name from the workflow config.
        columns: The columns of a loaded metrics.csv DataFrame.

    Returns:
        The column name actually present in `columns`, preferring the bare
        name, or None if neither the bare nor "_epoch"-suffixed name exists.
    """
    if metric_name in columns:
        return metric_name
    epoch_column = f"{metric_name}_epoch"
    if epoch_column in columns:
        return epoch_column
    return None


def best_metric_value(
    csv_path: Path, metric_name: str, metric_mode: MetricMode
) -> float | None:
    """Reads a run's CSV log and returns the best value of `metric_name` over the run.

    Args:
        csv_path: Path to a Lightning CSVLogger metrics.csv file.
        metric_name: The metric column to read.
        metric_mode: "max" or "min" - which extremum is the best value.

    Returns:
        The best value, or None if the metric column is absent/empty.
    """
    dataframe = pd.read_csv(csv_path)
    column = resolve_metric_column(metric_name, dataframe.columns)
    if column is None:
        return None
    # A diverged run can log a NaN val/loss yet a finite, degenerate derived
    # metric (e.g. val/sic), so epochs with a non-finite loss are dropped first.
    loss_column = resolve_metric_column("val/loss", dataframe.columns)
    if loss_column is not None:
        dataframe = cast(pd.DataFrame, dataframe[dataframe[loss_column].notna()])
    values = cast(pd.Series, dataframe[column].dropna())
    if values.empty:
        return None
    return float(values.max() if metric_mode == "max" else values.min())


def collect_results(
    layout: SslFinetuneBenchmarkLayout,
    task: str,
    allow_missing: bool = False,
) -> list[RunResult]:
    """Gathers each completed run's best metric value.

    Args:
        layout: The run grid of the workflow.
        task: Task name, e.g. "jetclass", "cwola", "toptag".
        allow_missing: If False, raise when any expected run has no usable
            metric; if True, list the missing cells and continue.

    Returns:
        One RunResult per run whose metrics.csv was found and readable.

    Raises:
        RuntimeError: When `allow_missing` is False and one or more expected
            runs have no usable metric value.
    """
    grid = layout.task_grid(task)
    results: list[RunResult] = []
    missing: list[str] = []
    for spec in layout.run_specs(task):
        run_dir = layout.run_dir(task, spec)
        cell = f"{spec['family']}/{spec['mode']}/size{spec['size']}/seed{spec['seed']}"
        latest_csv = find_latest_metrics_csv(run_dir)
        if latest_csv is None:
            missing.append(f"{cell}: no metrics.csv under {run_dir}")
            continue
        value = best_metric_value(latest_csv, grid["metric_name"], grid["metric_mode"])
        if value is None:
            missing.append(
                f"{cell}: newest metrics.csv {latest_csv} has no usable "
                f"'{grid['metric_name']}' values"
            )
            continue
        results.append(
            RunResult(
                family=spec["family"],
                mode=spec["mode"],
                size=spec["size"],
                seed=spec["seed"],
                best_value=value,
            )
        )
    if missing:
        summary = "\n".join(f"  {entry}" for entry in missing)
        message = (
            f"{len(missing)} expected {task!r} run(s) have no usable "
            f"'{grid['metric_name']}':\n{summary}"
        )
        if not allow_missing:
            raise RuntimeError(message + "\n(pass --allow-missing to plot anyway)")
        print(f"warning: {message}", file=sys.stderr)
    return results


def aggregate_results(results: list[RunResult]) -> pd.DataFrame:
    """Aggregates per-seed results into per (family, mode, size) mean/std.

    Args:
        results: Per-run best metric values.

    Returns:
        A DataFrame with "family", "mode", "size", "mean", "std" columns.
    """
    dataframe = pd.DataFrame.from_records(cast(list[dict[str, object]], results))
    return (
        dataframe.groupby(["family", "mode", "size"])["best_value"]
        .agg(["mean", "std"])
        .reset_index()
    )


def visible_frame(
    aggregated: pd.DataFrame, hidden_modes: Sequence[str]
) -> pd.DataFrame:
    """Drops the hidden finetune modes from an aggregated frame."""
    keep = ~aggregated["mode"].isin(list(hidden_modes))
    return cast("pd.DataFrame", aggregated.loc[keep])


@dataclass(frozen=True)
class _PanelAxes:
    """The axes of one figure: optional frozen panel and the main panel."""

    frozen: Axes | None
    main: Axes


def _draw_series(
    axes: Axes, frame: pd.DataFrame, styles: dict[str, tuple[str, LineStyle]]
) -> None:
    """Draws one line with a one-std band per (family, mode) group of `frame`."""
    grouped = cast(
        "list[tuple[tuple[str, str], pd.DataFrame]]",
        list(frame.groupby(["family", "mode"], sort=True)),
    )
    for (family, mode), group in grouped:
        group = group.sort_values("size")
        color, linestyle = styles[family]
        axes.plot(
            group["size"],
            group["mean"],
            marker=_MODE_MARKERS[mode],
            linestyle=linestyle,
            color=color,
            markerfacecolor=SURFACE_COLOR if mode == _SCRATCH_MODE else color,
        )
        std = group["std"].fillna(0.0)
        axes.fill_between(
            group["size"],
            group["mean"] - std,
            group["mean"] + std,
            color=color,
            alpha=0.15,
            linewidth=0,
        )


def _style_axes(axes: Axes) -> None:
    """Applies the log x-scale, grid and tick colours shared by both panels."""
    axes.set_xscale("log")
    axes.grid(True, which="both", color=GRID_COLOR, linewidth=0.8)
    axes.tick_params(colors=SECONDARY_INK)


def _add_legend(
    fig: Figure,
    frame: pd.DataFrame,
    layout: SslFinetuneBenchmarkLayout,
    styles: dict[str, tuple[str, LineStyle]],
    label_style: LabelStyle,
    show_modes: bool,
) -> Legend:
    """Adds one legend right of the panels: the series, plus the finetune modes if `show_modes`."""
    present_families = set(frame["family"])
    series_handles = [
        Line2D(
            [],
            [],
            color=styles[family][0],
            linestyle=styles[family][1],
            label=method_and_model_label(family, label_style),
        )
        for family in layout.family_names
        if family in present_families
    ]
    present_modes = set(frame["mode"])
    mode_handles = [
        Line2D(
            [],
            [],
            color=SECONDARY_INK,
            marker=_MODE_MARKERS[mode],
            linestyle="none",
            markerfacecolor=SURFACE_COLOR if mode == _SCRATCH_MODE else SECONDARY_INK,
            label=mode_label(mode, label_style),
        )
        for mode in _MODE_MARKERS
        if mode in present_modes and show_modes
    ]
    return add_right_legend(fig, [*series_handles, *mode_handles])


def _build_panel_axes(fig: Figure, two_panels: bool) -> _PanelAxes:
    """Builds the frozen | finetuned grid, or a single panel."""
    grid = fig.add_gridspec(1, 2 if two_panels else 1)
    frozen = fig.add_subplot(grid[0, 0]) if two_panels else None
    main = fig.add_subplot(
        grid[0, 1] if two_panels else grid[0, 0], sharex=frozen, sharey=frozen
    )
    if frozen is not None:
        main.tick_params(labelleft=False)
    return _PanelAxes(frozen, main)


def _label_panels(axes: _PanelAxes, metric_label: str) -> None:
    """Sets titles, axis labels and the shared metric label on the panels."""
    first = axes.frozen if axes.frozen is not None else axes.main
    first.set_ylabel(metric_label, color=PRIMARY_INK)
    if axes.frozen is not None:
        axes.frozen.set_title(FROZEN_PANEL_TITLE)
        axes.frozen.set_xlabel(_X_LABEL, color=PRIMARY_INK)
        axes.main.set_title(FINETUNED_PANEL_TITLE)
    axes.main.set_xlabel(_X_LABEL, color=PRIMARY_INK)


def plot_metric_vs_datasize(
    aggregated: pd.DataFrame,
    layout: SslFinetuneBenchmarkLayout,
    metric_name: str,
    output_path: Path,
    label_style: LabelStyle = LabelStyle.CONFIG,
    hidden_modes: Sequence[str] = (),
    y_min: float | None = None,
    panels: PanelMode = "split",
) -> None:
    """Plots a downstream metric vs. data size and saves a PDF and a PNG.

    In split mode, when both frozen-embedding and finetuned runs are visible, the
    left panel shows the frozen runs and the right panel the finetuned and
    from-scratch runs, sharing one y-axis and one legend; otherwise (or in combined
    mode) a single panel is drawn.

    Args:
        aggregated: Output of `aggregate_results`.
        layout: The run grid, for its fixed family order.
        metric_name: Metric name, used for the y-axis label.
        output_path: Output path; its suffix is replaced by `.pdf` and `.png`.
        label_style: Whether legend labels use raw config keys or publication
            names.
        hidden_modes: Finetune modes to leave out of the figure.
        y_min: Lower limit for the y-axis, or None to autoscale.
        panels: "split" draws frozen runs and finetuned/scratch runs in two panels
            whenever both are visible, so the legend lists series only;
            "combined" draws every visible run in one panel and the legend also
            lists the finetune-mode markers.
    """
    styles = series_styles(layout.family_names)
    frame = visible_frame(aggregated, hidden_modes)
    is_frozen = frame["mode"] == _FROZEN_MODE
    two_panels = panels == "split" and bool(is_frozen.any() and not is_frozen.all())
    frozen_frame = cast("pd.DataFrame", frame.loc[is_frozen]) if two_panels else None
    main_frame = cast("pd.DataFrame", frame.loc[~is_frozen]) if two_panels else frame

    with standard_style():
        width, height = publication_figsize(2)
        fig = plt.figure(
            figsize=(width * _LEGEND_WIDTH_FACTOR, height * _LEGEND_HEIGHT_FACTOR),
            facecolor=SURFACE_COLOR,
        )
        axes = _build_panel_axes(fig, two_panels)
        for panel in (axes.frozen, axes.main):
            if panel is not None:
                panel.set_facecolor(SURFACE_COLOR)
                _style_axes(panel)

        if axes.frozen is not None and frozen_frame is not None:
            _draw_series(axes.frozen, frozen_frame, styles)
        _draw_series(axes.main, main_frame, styles)
        if y_min is not None:
            axes.main.set_ylim(bottom=y_min)
        _label_panels(axes, metric_axis_label(metric_name, label_style))
        _add_legend(fig, frame, layout, styles, label_style, show_modes=not two_panels)
        save_figure(fig, output_path)
        plt.close(fig)


def main() -> None:
    """CLI entry point: parses args and produces one task's metric-vs-datasize plot."""
    parser = argparse.ArgumentParser(
        description=(
            "Plot a downstream metric vs. training-sample count for one SSL finetune "
            "benchmark task."
        )
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--finetune-root",
        type=Path,
        required=True,
        help="Shared finetune output root (workflow/config/finetune_root.yaml).",
    )
    parser.add_argument(
        "--task",
        type=str,
        required=True,
        help="Task name, e.g. jetclass, cwola, toptag.",
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        default=None,
        metavar="METHOD",
        help="Methods of the config to plot, in plotting order (default: all).",
    )
    parser.add_argument("--output", type=Path, required=True)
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
        help="Where to write the publication-labelled figure (required for 'both').",
    )
    parser.add_argument(
        "--hidden-modes",
        nargs="*",
        default=None,
        metavar="MODE",
        help="Finetune modes to leave out of the figure (default: none).",
    )
    parser.add_argument(
        "--panels",
        type=str,
        default="split",
        choices=("split", "combined"),
        help="Frozen and finetuned runs in two panels (split) or one panel (combined).",
    )
    parser.add_argument(
        "--allow-missing",
        action="store_true",
        help="Plot even when some expected runs have no usable metric (default: error).",
    )
    args = parser.parse_args()

    try:
        renders = render_targets(args.label_style, args.output, args.publication_output)
        layout = SslFinetuneBenchmarkLayout(
            args.config, args.finetune_root, args.methods
        )
    except ValueError as error:
        parser.error(str(error))
    results = collect_results(layout, args.task, allow_missing=args.allow_missing)
    if not results:
        raise RuntimeError(
            f"No usable results found for task {args.task!r} under {layout.finetune_root}"
        )
    aggregated = aggregate_results(results)
    grid = layout.task_grid(args.task)
    hidden_modes = () if args.hidden_modes is None else tuple(args.hidden_modes)
    for style, path in renders:
        plot_metric_vs_datasize(
            aggregated,
            layout,
            grid["metric_name"],
            path,
            style,
            hidden_modes=hidden_modes,
            y_min=grid["y_min"],
            panels=args.panels,
        )
    aggregated.to_csv(args.output.with_suffix(".csv"), index=False)


if __name__ == "__main__":
    main()
