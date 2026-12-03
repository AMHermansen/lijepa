"""Shared fragment stacks and hook helpers for SSL pretraining workflows."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TypeAlias, TypeVar

from lijepa.ssl.converged_probe_report import converged_probe_path

T = TypeVar("T")

FragmentStack: TypeAlias = Mapping[str, str]

LGATR_PRODUCTION_PRETRAIN: FragmentStack = {
    "skeleton": "fragments/skeletons/pretrain_skeleton_jetclass.yaml",
    "method": "fragments/methods/lejepa_method_lgatr_scalar_pool.yaml",
    "encoder": "fragments/encoders/lgatr_encoder_pretrain_96s32v8h_6blk.yaml",
    "pooling": "fragments/pooling/lgatr_pooling_pretrain_class_attention.yaml",
    "data_mode": "fragments/data_modes/pretrain_data_scalar_feature_mode_drop_kinematics.yaml",
    "budget": "fragments/budgets/pretrain_budget_ablation_single_gpu.yaml",
}

SCALAR_TRANSFORMER_PRODUCTION_PRETRAIN: FragmentStack = {
    "skeleton": "fragments/skeletons/pretrain_skeleton_jetclass.yaml",
    "method": "fragments/methods/lejepa_method_scalar_transformer.yaml",
    "encoder": "fragments/encoders/scalar_transformer_encoder_pretrain_128d_8h_6blk.yaml",
    "pooling": "fragments/pooling/scalar_transformer_pooling_pretrain_class_attention.yaml",
    "data_mode": "fragments/data_modes/pretrain_data_scalar_feature_mode_all.yaml",
    "budget": "fragments/budgets/pretrain_budget_ablation_single_gpu.yaml",
}

FAMILY_BASES: Mapping[str, FragmentStack] = {
    "lgatr": LGATR_PRODUCTION_PRETRAIN,
    "scalar_transformer": SCALAR_TRANSFORMER_PRODUCTION_PRETRAIN,
}

# The only place a finetune pooling head is chosen: each pretrain pooling fragment maps to the
# finetune fragment that loads that head's weights.
FINETUNE_POOLING_FRAGMENTS: Mapping[str, str] = {
    "fragments/pooling/lgatr_pooling_pretrain_class_attention.yaml": (
        "fragments/pooling/lgatr_pooling_finetune_class_attention.yaml"
    ),
    "fragments/pooling/scalar_transformer_pooling_pretrain_class_attention.yaml": (
        "fragments/pooling/scalar_transformer_pooling_finetune_class_attention.yaml"
    ),
}


# Method fragments whose model trains no pooling head, so the stack names no pooling fragment and
# the finetune head follows the method fragment: JetGPT finetunes on the last-token latent its
# pretraining probe reads, through a weight-free head, in every finetune mode.
FIXED_POOLING_METHOD_FRAGMENTS: Mapping[str, str] = {
    "fragments/methods/omnijet_gpt_method.yaml": "fragments/pooling/last_token_pooling_finetune_128.yaml",
}


# Architectures with no production pretrain stack in FAMILY_BASES, named by the method fragment whose
# model they are the from-scratch counterpart of: the causal JetGPT encoder.
METHOD_FRAGMENT_ARCHITECTURES: Mapping[str, str] = {
    "gpt": "fragments/methods/omnijet_gpt_method.yaml",
}


def build_stack(base: FragmentStack, **overrides: str) -> list[str]:
    """Layers role overrides onto a base fragment stack, preserving role order.

    Args:
        base: Ordered `{role: fragment_path}` mapping for a production family.
        overrides: Role values to replace or append.

    Returns:
        The resulting fragment paths in resolution order.
    """
    # A role absent from base is appended last; safe only while it overrides a
    # subtree no later base role also sets (true for the spurion role).
    return list({**base, **overrides}.values())


def finetune_pooling_fragment_for(stack_names: Sequence[str]) -> str:
    """Finetune pooling fragment paired with the pretrain pooling definition in a pretrain stack.

    Args:
        stack_names: Fragment names of a pretrain stack.

    Raises:
        ValueError: If the stack holds no, or several, entries of FINETUNE_POOLING_FRAGMENTS.
    """
    fixed = {FIXED_POOLING_METHOD_FRAGMENTS[name] for name in stack_names if name in FIXED_POOLING_METHOD_FRAGMENTS}
    if fixed:
        (fragment,) = fixed
        return fragment
    matches = [FINETUNE_POOLING_FRAGMENTS[name] for name in stack_names if name in FINETUNE_POOLING_FRAGMENTS]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one mapped pooling definition in {list(stack_names)}, found {matches}")
    return matches[0]


def baseline_finetune_pooling_fragment(family: str) -> str:
    """Finetune pooling fragment paired with a family's baseline pretrain stack, or its method fragment."""
    if family in METHOD_FRAGMENT_ARCHITECTURES:
        return finetune_pooling_fragment_for([METHOD_FRAGMENT_ARCHITECTURES[family]])
    return finetune_pooling_fragment_for(list(FAMILY_BASES[family].values()))


def config_flags(paths: Sequence[Path]) -> str:
    """Joins a --config fragment stack into repeated `--config <path>` flags."""
    return " ".join(f"--config {path}" for path in paths)


def ssl_out_dir_for(base_output_dir: Path, variant: str, seed: str) -> Path:
    """SSL pretrain output directory for a variant/seed."""
    return base_output_dir / variant / "ssl" / f"seed{seed}"


def ssl_last_ckpt_for(base_output_dir: Path, variant: str, seed: str) -> Path:
    """Rolling `save_last=True` checkpoint path for a variant/seed."""
    return ssl_out_dir_for(base_output_dir, variant, seed) / "ckpts" / "last.ckpt"


def resume_flag_for(last_ckpt: Path) -> str:
    """`--ckpt_path=<last_ckpt>` when the rolling checkpoint exists, else an empty string (visible in a dry run)."""
    return f"--ckpt_path={last_ckpt}" if last_ckpt.is_file() else ""


def ssl_confirm_for(base_output_dir: Path, variant: str, seed: str) -> Path:
    """Snakemake confirm-file path for a variant/seed's SSL pretrain run."""
    return ssl_out_dir_for(base_output_dir, variant, seed) / "confirm.txt"


def converged_probe_for(base_output_dir: Path, variant: str, seed: str | int) -> Path:
    """Converged-probe report path of a variant/seed SSL pretrain run."""
    return converged_probe_path(base_output_dir, variant, seed)


def ssl_ckpt_for(base_output_dir: Path, variant: str, seed: str | int) -> Path:
    """Best-checkpoint path of a variant/seed SSL pretrain run.

    Args:
        base_output_dir: Workflow output root.
        variant: Variant name.
        seed: Pretrain seed.

    Returns:
        `<base>/<variant>/ssl/seed<seed>/ckpts/best.ckpt`.
    """
    return base_output_dir / variant / "ssl" / f"seed{seed}" / "ckpts" / "best.ckpt"


def constant_hook(value: T) -> Callable[..., T]:
    """Returns a hook that ignores all arguments and always returns value."""

    def hook(*args: object, **kwargs: object) -> T:
        return value

    return hook


def linked_defaults_flags(
    probe_path: Path, lightning_config_path: Path, view_augmentation_path: Path
) -> str:
    """--probe/--lightning_config/--view_augmentation linked-default flags."""
    return (
        f"--probe={probe_path} "
        f"--lightning_config={lightning_config_path} "
        f"--view_augmentation={view_augmentation_path}"
    )


def format_run_name(variant: str, seed: str | int, *, template: str) -> str:
    """Formats a WandB run name from a template with {variant} and {seed} fields."""
    return template.format(variant=variant, seed=seed)


def sweep_tags_for(
    stage: str, variant: str, seed: str | int, *, sweep_label: str, variant_key: str
) -> list[str]:
    """WandB tags shared by every stage of one sweep point's run.

    Args:
        stage: Stage tag, e.g. "pretrain" or "finetune".
        variant: Swept value for this run.
        seed: Run seed.
        sweep_label: Sweep tag, e.g. "augmentation_sweep".
        variant_key: Tag key for the swept value, e.g. "aug_point".

    Returns:
        Tags in the order lejepa, sweep, stage, variant, seed.
    """
    return ["lejepa", sweep_label, stage, f"{variant_key}:{variant}", f"seed:{seed}"]
