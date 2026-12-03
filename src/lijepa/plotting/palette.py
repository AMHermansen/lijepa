"""Categorical colour assignment shared by every figure."""

import math
from collections.abc import Sequence

# Fixed categorical order, never cycled or reassigned per redraw.
CATEGORICAL_COLORS: tuple[str, ...] = (
    "#2a78d6",  # slot 0 - blue
    "#eb6834",  # slot 1 - orange
    "#1baf7a",  # slot 2 - aqua
    "#eda100",  # slot 3 - yellow
    "#e87ba4",  # slot 4 - magenta
    "#008300",  # slot 5 - green
    "#4a3aa7",  # slot 6 - violet
    "#e34948",  # slot 7 - red
)

# Raw method / architecture / family key -> canonical entity token.
_ENTITY_ALIASES: dict[str, str] = {
    "lgatrslim": "lgatr",
    "lgatr": "lgatr",
    "lgatr_nospurion": "lgatr_nospurion",
    "lejepa_lgatr": "lgatr",
    "scalar_transformer": "transformer",
    "transformer": "transformer",
    "lejepa_scalar": "transformer",
    "rino_scalar": "rino",
    "rino_student": "rino_student",
    "ssfm": "ssfm",
    "omnijet": "omnijet",
    "ssfm_cross_attention": "ssfm",
    "ssfm_memory_token": "ssfm",
    "ssfm_adaln": "ssfm",
    "omnijet_gpt_vq": "omnijet",
    "omnijet_gpt_vq_id": "omnijet",
    "omnijet_gpt_vq_ip": "omnijet",
    "omnijet_gpt_vq_id_ip": "omnijet",
    "scratch_lgatr": "scratch_lgatr",
    "scratch_scalar_transformer": "scratch_transformer",
    "scratch_gpt": "scratch_gpt",
}

# Brown outside CATEGORICAL_COLORS, perceptually separated from every other entity.
_RINO_HUE: str = "#7c4a02"

# Orchid outside CATEGORICAL_COLORS: no free categorical slot is far enough from the other entities.
_RINO_STUDENT_HUE: str = "#cc77df"

# Canonical entity -> hue (rino and rino_student use the standalone hues above). Slots
# {0,1,2,5,6} of CATEGORICAL_COLORS are used; slots 0-1 are the head-to-head encoders.
_ENTITY_HUE: dict[str, str] = {
    "lgatr": CATEGORICAL_COLORS[0],
    "transformer": CATEGORICAL_COLORS[1],
    "lgatr_nospurion": CATEGORICAL_COLORS[2],
    "rino": _RINO_HUE,
    "rino_student": _RINO_STUDENT_HUE,
    "ssfm": CATEGORICAL_COLORS[5],
    "omnijet": CATEGORICAL_COLORS[6],
}

# From-scratch (no checkpoint) entity -> hue: the hue of the architecture it baselines, so the pair
# reads as one backbone. Scratch arms are drawn dashed with hollow markers, which separates them
# from the solid pretrained arms of the same hue.
_SCRATCH_HUE: dict[str, str] = {
    "scratch_lgatr": _ENTITY_HUE["lgatr"],
    "scratch_transformer": _ENTITY_HUE["transformer"],
    "scratch_gpt": _ENTITY_HUE["omnijet"],
}

# Lavender outside CATEGORICAL_COLORS: no free categorical slot is far enough from the other regimes.
_SO13_ONLY_HUE: str = "#d4a5ff"

# Light green outside CATEGORICAL_COLORS: slot 4 (magenta) is too close to the JetCLR + SO(1,3) red.
_SO13_MASKED_HUE: str = "#b8e986"

# Neutral grey for the masking-only reference regime, outside the chromatic categorical slots.
_MASK_ONLY_HUE: str = "#555555"

# View-augmentation regime -> hue; a categorical axis separate from the entities above.
_AUGMENTATION_HUE: dict[str, str] = {
    "rino_so13": CATEGORICAL_COLORS[0],
    "rino": CATEGORICAL_COLORS[2],
    "jetclr": CATEGORICAL_COLORS[3],
    "jetclr_so13": CATEGORICAL_COLORS[7],
    "so13_only": _SO13_ONLY_HUE,
    "so13_masked": _SO13_MASKED_HUE,
    "mask_only": _MASK_ONLY_HUE,
}

# OKLCH lightness band (darkest, lightest) for arms that share one entity, first arm darkest.
_SHADE_BAND: tuple[float, float] = (0.44, 0.72)

# Entities whose sibling shades are fixed: a key's shade follows its position in the
# tuple, independent of which siblings share a figure.
_SHADE_GROUPS: dict[str, tuple[str, ...]] = {
    "ssfm": ("ssfm_cross_attention", "ssfm_memory_token", "ssfm_adaln"),
}

# sRGB <-> OKLab (Ottosson), used to step a hue to a target lightness.
_LMS_FROM_LINEAR_RGB = (
    (0.4122214708, 0.5363325363, 0.0514459929),
    (0.2119034982, 0.6806995451, 0.1073969566),
    (0.0883024619, 0.2817188376, 0.6299787005),
)
_OKLAB_FROM_LMS = (
    (0.2104542553, 0.7936177850, -0.0040720468),
    (1.9779984951, -2.4285922050, 0.4505937099),
    (0.0259040371, 0.7827717662, -0.8086757660),
)
_LMS_FROM_OKLAB = (
    (1.0, 0.3963377774, 0.2158037573),
    (1.0, -0.1055613458, -0.0638541728),
    (1.0, -0.0894841775, -1.2914855480),
)
_LINEAR_RGB_FROM_LMS = (
    (4.0767416621, -3.3077115913, 0.2309699292),
    (-1.2684380046, 2.6097574011, -0.3413193965),
    (-0.0041960863, -0.7034186147, 1.7076147010),
)


def canonical_entity(key: str) -> str:
    """Maps a raw method / architecture / family key to its canonical entity.

    Args:
        key: A method, encoder or finetune-benchmark series key.

    Returns:
        The canonical entity token ("lgatr", "lgatr_nospurion", "transformer",
        "rino", "rino_student", "ssfm", "omnijet", "scratch_lgatr",
        "scratch_transformer", "scratch_gpt").

    Raises:
        KeyError: If the key is not registered.
    """
    try:
        return _ENTITY_ALIASES[key]
    except KeyError:
        known = ", ".join(sorted(_ENTITY_ALIASES))
        raise KeyError(
            f"unregistered plot entity {key!r}; known keys: {known}"
        ) from None


def hue_for(key: str) -> str:
    """Returns the fixed ``#rrggbb`` hue for a method / architecture / family key.

    Args:
        key: A raw config key; aliases of one entity share a hue.

    Returns:
        The entity's categorical hue.

    Raises:
        KeyError: If the key is not registered.
    """
    entity = canonical_entity(key)
    return _SCRATCH_HUE[entity] if entity in _SCRATCH_HUE else _ENTITY_HUE[entity]


def is_scratch_key(key: str) -> bool:
    """Whether a method / architecture / family key names a from-scratch (no checkpoint) arm.

    Args:
        key: A raw config key.

    Returns:
        True for the ``scratch_*`` family keys of the SSL finetune benchmark.

    Raises:
        KeyError: If the key is not registered.
    """
    return canonical_entity(key) in _SCRATCH_HUE


def augmentation_hue(key: str) -> str:
    """Returns the fixed ``#rrggbb`` hue for a view-augmentation regime key.

    Args:
        key: A regime key ("rino_so13", "rino", "jetclr", "jetclr_so13", "so13_only",
            "so13_masked", "mask_only").

    Returns:
        The regime's categorical hue.

    Raises:
        KeyError: If the key is not registered.
    """
    try:
        return _AUGMENTATION_HUE[key]
    except KeyError:
        known = ", ".join(sorted(_AUGMENTATION_HUE))
        raise KeyError(
            f"unregistered augmentation regime {key!r}; known keys: {known}"
        ) from None


def shaded_hues(keys: Sequence[str]) -> dict[str, str]:
    """Assigns each key a hue, shading keys that share an entity light-to-dark.

    Args:
        keys: Method keys in the order they should be shaded; the first key of a
            shared entity is drawn darkest.

    Returns:
        A mapping from each input key to an ``#rrggbb`` hex colour. A key that is
        the only present member of its entity keeps that entity's unshaded hue,
        unless the entity is a registered ``_SHADE_GROUPS`` group, in which case
        its shade is fixed by its position in the full group so it matches
        figures where its siblings are also drawn.

    Raises:
        KeyError: If any key is not registered.
    """
    members: dict[str, list[str]] = {}
    for key in keys:
        members.setdefault(canonical_entity(key), []).append(key)

    colors: dict[str, str] = {}
    for entity, entity_keys in members.items():
        anchor = _ENTITY_HUE[entity]
        group = _SHADE_GROUPS.get(entity)
        span = _SHADE_BAND[1] - _SHADE_BAND[0]
        if group is not None:
            for key in entity_keys:
                lightness = _SHADE_BAND[0] + span * group.index(key) / (len(group) - 1)
                colors[key] = shade_at_lightness(anchor, lightness)
        elif len(entity_keys) == 1:
            colors[entity_keys[0]] = anchor
        else:
            for index, key in enumerate(entity_keys):
                lightness = _SHADE_BAND[0] + span * index / (len(entity_keys) - 1)
                colors[key] = shade_at_lightness(anchor, lightness)
    return colors


def shade_at_lightness(color: str, lightness: float) -> str:
    """Restates an sRGB colour at a target OKLCH lightness, holding hue and chroma.

    Args:
        color: An ``#rrggbb`` hex colour.
        lightness: Target OKLCH lightness in [0, 1].

    Returns:
        The restated colour as an ``#rrggbb`` hex string.
    """
    _, green_axis, blue_axis = hex_to_oklab(color)
    return _oklab_to_hex((lightness, green_axis, blue_axis))


def hex_to_oklab(color: str) -> tuple[float, float, float]:
    """Converts an ``#rrggbb`` hex colour to OKLab.

    Args:
        color: An ``#rrggbb`` hex colour.

    Returns:
        The ``(lightness, green_axis, blue_axis)`` OKLab triple.
    """
    digits = color.lstrip("#")
    linear_rgb = [
        _srgb_channel_to_linear(int(digits[index : index + 2], 16) / 255)
        for index in (0, 2, 4)
    ]
    lms = [
        sum(weight * channel for weight, channel in zip(row, linear_rgb, strict=True))
        for row in _LMS_FROM_LINEAR_RGB
    ]
    lms = [math.copysign(abs(value) ** (1 / 3), value) for value in lms]
    oklab = [
        sum(weight * value for weight, value in zip(row, lms, strict=True))
        for row in _OKLAB_FROM_LMS
    ]
    return (oklab[0], oklab[1], oklab[2])


def _oklab_to_hex(oklab: tuple[float, float, float]) -> str:
    """Converts an OKLab triple to an "#rrggbb" hex colour, clipping out of gamut."""
    lms = [
        sum(weight * value for weight, value in zip(row, oklab, strict=True)) ** 3
        for row in _LMS_FROM_OKLAB
    ]
    linear_rgb = [
        sum(weight * value for weight, value in zip(row, lms, strict=True))
        for row in _LINEAR_RGB_FROM_LMS
    ]
    channels = [
        round(255 * min(1.0, max(0.0, _linear_to_srgb_channel(value))))
        for value in linear_rgb
    ]
    return "#" + "".join(f"{channel:02x}" for channel in channels)


def _srgb_channel_to_linear(channel: float) -> float:
    """Undoes the sRGB transfer function on one channel."""
    if channel <= 0.04045:
        return channel / 12.92
    return ((channel + 0.055) / 1.055) ** 2.4


def _linear_to_srgb_channel(value: float) -> float:
    """Applies the sRGB transfer function to one linear channel."""
    if value <= 0.0031308:
        return 12.92 * value
    return 1.055 * value ** (1 / 2.4) - 0.055
