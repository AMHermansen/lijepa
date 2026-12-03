"""Configuration of the per-jet training views."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ViewAugmentationConfig:
    """Controls how the `num_views` per-jet training views are constructed.

    Parameters:
        num_views: Total number of views per jet used for the SSL losses
            during training (must be >= 2). When `include_full_view`
            is set, one of these `num_views` slots is the initial jet.
        keep_fraction_min: Minimum fraction of valid tracks kept per masked
            view.
        keep_fraction_max: Maximum fraction of valid tracks kept per masked
            view.
        include_full_view: If True, one of the `num_views` training views is
            the full jet.
        smear_strength: Standard deviation of the Gaussian angular-position
            noise applied to each masked view's tracks (see
            `smear_angular_position`), scaled by `1 / pt`. Defaults to `0.1`;
            `0.0` disables smearing.
        smear_pt_clip_min: Minimum pT in GeV used in the smearing's `1/pt`
            scaling, preventing near-zero-pT constituents from getting
            arbitrarily large noise.
        collinear_fill: If True, grow each masked view with collinear
            splittings of a random subset of its valid tracks. `False` (the default) disables it.
        collinear_split_count_fraction_min: Minimum fraction of a view's
            valid tracks split into parent/daughter pairs when
            `collinear_fill` is enabled.
        collinear_split_count_fraction_max: Maximum fraction of a view's
            valid tracks split into parent/daughter pairs when
            `collinear_fill` is enabled.
        recluster_subjet_counts: Target exclusive-subjet counts; each masked
            view samples one and has its constituents merged into that many
            subjets. Requires the data module to precompute `subjet_labels`
            for the same counts. `None` (the default) or an empty list
            disables reclustering.
        lorentz_boost_sigma: Standard deviation of the Lorentz boost `beta`
            applied per masked view. Defaults to `0.3`; `0.0` disables the
            boost.
        lorentz_rotation: Whether the Lorentz transform composes a random
            spatial rotation with the boost. Defaults to `True`; `False`
            disables it. The Lorentz transform is applied after every other
            augmentation.
    """

    num_views: int = 4
    keep_fraction_min: float = 0.7
    keep_fraction_max: float = 0.7
    include_full_view: bool = True
    smear_strength: float = 0.1
    smear_pt_clip_min: float = 1.0
    collinear_fill: bool = field(kw_only=True)
    collinear_split_count_fraction_min: float = 0.1
    collinear_split_count_fraction_max: float = 0.5
    recluster_subjet_counts: list[int] | None = None
    lorentz_boost_sigma: float = field(kw_only=True)
    lorentz_rotation: bool = field(kw_only=True)
