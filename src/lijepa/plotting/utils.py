from contextlib import contextmanager
from enum import Enum
from importlib.resources import as_file, files
from pathlib import Path
from typing import Iterator, Literal, Sequence

from matplotlib import font_manager, pyplot as plt
from matplotlib.artist import Artist
from matplotlib.figure import Figure
from matplotlib.legend import Legend
from typing_extensions import TypeAlias

LabelAxis: TypeAlias = Literal["method", "architecture"]
LEJEPA_DISPLAY_NAME = "LeJEPA"


class LabelStyle(Enum):
    """Which set of display names a figure uses."""

    CONFIG = "config"
    PUBLICATION = "publication"


SURFACE_COLOR: str = "#fcfcfb"
PRIMARY_INK: str = "#0b0b0b"
SECONDARY_INK: str = "#52514e"
GRID_COLOR: str = "#e1e0d9"
FROZEN_PANEL_TITLE = "Frozen embedding"
FINETUNED_PANEL_TITLE = "Finetuned"
_STYLE_PACKAGE = "lijepa.plotting"
_STYLE_FILE = "standard.mplstyle"
_FONT_DIR = Path("/usr/share/fonts/urw-base35")
_FONT_GLOB = "NimbusRoman-*.otf"
_PROBE_YLABEL_ORDER: tuple[str, str] = ("MLP probe", "Linear probe")

_METHOD_LABELS: dict[str, str] = {
    "lejepa_lgatr": f"{LEJEPA_DISPLAY_NAME} (L-GATr-slim)",
    "lejepa_scalar": f"{LEJEPA_DISPLAY_NAME} (Transformer)",
    "rino_scalar": "Self-Distillation",
    "omnijet_gpt_vq": "NTP Transformer (VQ)",
    "omnijet_gpt_vq_id": "NTP Transformer (VQ+ID)",
    "omnijet_gpt_vq_ip": "NTP Transformer (VQ+IP)",
    "omnijet_gpt_vq_id_ip": "NTP Transformer (VQ+ID+IP)",
    "ssfm_cross_attention": "SSFM (cross-attn)",
    "ssfm_memory_token": "SSFM (memory-token)",
    "ssfm_adaln": "SSFM (adaLN)",
}
_SERIES_PARTS: dict[str, tuple[str, str]] = {
    "lgatrslim": (LEJEPA_DISPLAY_NAME, "L-GATr-slim"),
    "scalar_transformer": (LEJEPA_DISPLAY_NAME, "Transformer"),
    "rino_student": ("Self-Distillation", "Transformer"),
    "ssfm": ("SSFM", "Transformer"),
    "omnijet": ("NTP", "Causal Transformer"),
    "scratch_lgatr": ("Scratch", "L-GATr-slim"),
    "scratch_scalar_transformer": ("Scratch", "Transformer"),
    "scratch_gpt": ("Scratch", "Causal Transformer"),
}
_ARCHITECTURE_LABELS: dict[str, str] = {
    "transformer": "Transformer",
    "lgatr": "L-GATr-slim",
    "lgatr_nospurion": "L-GATr-slim (no spurions)",
}
_VARIANT_LABELS: dict[str, str] = {
    "rino_so13": "RINO",
    "rino": "RINO no SO(1,3)",
    "jetclr": "JetCLR",
    "jetclr_so13": "JetCLR + SO(1,3)",
    "so13_only": "SO(1,3) only",
    "so13_masked": "SO(1,3) + masking",
    "mask_only": "Masking only",
}
_MODE_LABELS: dict[str, str] = {
    "scratch": "From scratch",
    "finetune": "Fine-tune",
    "frozen_backbone_and_pooling": "Linear probe",
}
_AXIS_ENTRIES: dict[LabelAxis, dict[str, str]] = {
    "method": _METHOD_LABELS,
    "architecture": _ARCHITECTURE_LABELS,
}


def publication_figsize(aspect: Literal[2, 3]) -> tuple[float, float]:
    """Returns the figure size in inches for the given width-to-height ratio.

    The width is the style sheet's `figure.figsize` width, so the style sheet
    must be active when this is called.

    Args:
        aspect: Width-to-height ratio, either 2 or 3.

    Returns:
        Figure size in inches, for use as `figsize`.
    """
    width_inches = float(plt.rcParams["figure.figsize"][0])
    return width_inches, width_inches / aspect


def save_figure(fig: Figure, path_stem: Path) -> list[Path]:
    """Writes the figure as PDF and PNG next to each other.

    Args:
        fig: Figure to save.
        path_stem: Output path; any suffix is replaced by ``.pdf`` and ``.png``.

    Returns:
        The written paths, PDF first.
    """
    written = [path_stem.with_suffix(".pdf"), path_stem.with_suffix(".png")]
    for path in written:
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path)
    return written


def _register_serif_fonts() -> None:
    """Registers the Nimbus Roman files so matplotlib resolves the serif family."""
    for font_path in sorted(_FONT_DIR.glob(_FONT_GLOB)):
        font_manager.fontManager.addfont(str(font_path))


@contextmanager
def standard_style() -> Iterator[None]:
    """Applies the house style for the duration of the ``with`` block only."""
    _register_serif_fonts()
    with as_file(files(_STYLE_PACKAGE) / _STYLE_FILE) as style_path:
        with plt.style.context(str(style_path)):
            yield


def add_bottom_legend(
    fig: Figure,
    handles: Sequence[Artist],
    num_columns: int,
    title: str | None = None,
) -> Legend:
    """Adds one legend below all panels, inside the figure canvas.

    Args:
        fig: Figure to add the legend to.
        handles: Legend handles with labels set.
        num_columns: Number of legend columns.
        title: Optional legend title.

    Returns:
        The legend.
    """
    return fig.legend(
        handles=list(handles),
        loc="outside lower center",
        ncols=num_columns,
        title=title,
        frameon=False,
    )


def add_right_legend(
    fig: Figure,
    handles: Sequence[Artist],
    title: str | None = None,
) -> Legend:
    """Adds one single-column legend to the right of all panels, inside the figure canvas.

    Args:
        fig: Figure to add the legend to.
        handles: Legend handles with labels set.
        title: Optional legend title.

    Returns:
        The legend.
    """
    return fig.legend(
        handles=list(handles),
        loc="outside right center",
        ncols=1,
        title=title,
        frameon=False,
        labelspacing=0.6,
    )


def method_and_model_label(key: str, style: LabelStyle) -> str:
    """Two-line legend label: pretraining method, then the model in brackets.

    Args:
        key: A series key of the SSL finetune benchmark (a method or a ``scratch_<architecture>``).
        style: Which display-name set to use.

    Returns:
        The raw key for the config style, otherwise "<method>\\n(<model>)". An unregistered
        key falls back to the raw key.
    """
    parts = _SERIES_PARTS.get(key)
    if style is LabelStyle.CONFIG or parts is None:
        return key
    return f"{parts[0]}\n({parts[1]})"


def variant_label(key: str, style: LabelStyle) -> str:
    """Display name for a checkpoint-variant key."""
    return key if style is LabelStyle.CONFIG else _VARIANT_LABELS.get(key, key)


def mode_label(key: str, style: LabelStyle) -> str:
    """Display name for a finetune-mode key."""
    return key if style is LabelStyle.CONFIG else _MODE_LABELS.get(key, key)


def probe_accuracy_ylabel(probe_labels: Sequence[str]) -> str:
    """Y-axis label naming which probe-accuracy metric(s) a figure draws.

    Args:
        probe_labels: The probe display labels present in the figure (values
            from a ``PROBE_METRICS``-style table, e.g. "Linear probe",
            "MLP probe").

    Returns:
        "MLP-Accuracy" or "Linear-Accuracy" for a single probe, or
        "MLP-Accuracy / Linear-Accuracy" when both are drawn together.
    """
    present = [label for label in _PROBE_YLABEL_ORDER if label in probe_labels]
    return " / ".join(f"{label.split()[0]}-Accuracy" for label in present)


def resolve_labels(
    keys: Sequence[str], style: LabelStyle, axis: LabelAxis
) -> dict[str, str]:
    """Resolves the keys drawn in one figure to their display names.

    Args:
        keys: The keys about to be drawn.
        style: Which display-name set to use.
        axis: Which registry the keys belong to.

    Returns:
        A mapping from each input key to its display name; the raw key for the
        config style or an unregistered key.
    """
    if style is LabelStyle.CONFIG:
        return {key: key for key in keys}
    return {key: _AXIS_ENTRIES[axis].get(key, key) for key in keys}


def render_targets(
    label_style: str, config_output: Path, publication_output: Path | None
) -> list[tuple[LabelStyle, Path]]:
    """Expands a ``--label-style`` choice into the figures to render.

    Args:
        label_style: "config", "publication" or "both".
        config_output: The ``--output`` path (raw-key figure).
        publication_output: The ``--publication-output`` path, if given.

    Returns:
        One ``(style, path)`` pair per figure to draw.

    Raises:
        ValueError: If ``label_style`` is unknown, or "both" was requested
            without a publication output path.
    """
    if label_style == "config":
        return [(LabelStyle.CONFIG, config_output)]
    if label_style == "publication":
        return [(LabelStyle.PUBLICATION, publication_output or config_output)]
    if label_style == "both":
        if publication_output is None:
            raise ValueError(
                "--label-style both needs a publication output path as well as --output"
            )
        return [
            (LabelStyle.CONFIG, config_output),
            (LabelStyle.PUBLICATION, publication_output),
        ]
    raise ValueError(f"unknown label style {label_style!r}")
