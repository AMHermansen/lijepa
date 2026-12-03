"""Collects the augmentation sweep's finetune performance from WandB into one CSV.

Each (finetune arm, finetune seed) of workflow/config/lejepa_augmentation_sweep.yaml has a finetune
run and a final-validate run. The per-run CSV row holds the validation accuracy of the
final-validate run (the finetune's best checkpoint on the full validation set), plus both runs'
WandB states. A summary CSV aggregates the finished runs of each arm over the seeds, and a
difference CSV gives the spurion minus no-spurion accuracy per augmentation.
"""

import argparse
import math
from collections.abc import Sequence
from itertools import product
from pathlib import Path
from typing import TypedDict, cast

import pandas as pd
import wandb
from omegaconf import OmegaConf
from wandb.apis.public import Run

SPURION_ENCODER = "lgatr"
NO_SPURION_ENCODER = "lgatr_nospurion"
FINETUNE_ACCURACY_KEY = "val/acc_epoch"


class FinetuneRow(TypedDict):
    """One (arm, seed) row of the finetune results CSV."""

    aug_point: str
    encoder: str
    augmentation: str
    seed: int
    finetune_state: str
    final_validate_state: str
    final_validate_val_acc: float


class SummaryRow(TypedDict):
    """Final-validate accuracy of one arm aggregated over its finished seeds."""

    encoder: str
    augmentation: str
    num_seeds: int
    mean_val_acc: float
    std_val_acc: float
    sem_val_acc: float


class DifferenceRow(TypedDict):
    """Spurion minus no-spurion final-validate accuracy for one augmentation."""

    augmentation: str
    difference: float
    sem_difference: float


def pick_run(runs: Sequence[Run]) -> Run | None:
    """Picks the run to report among those sharing a display name.

    Args:
        runs: WandB runs with one display name.

    Returns:
        The finished run created last, else the run created last, else None for no runs.
    """
    if not runs:
        return None
    finished = [run for run in runs if run.state == "finished"]
    return max(finished or runs, key=lambda run: run.created_at)


def summarise(rows: Sequence[FinetuneRow]) -> list[SummaryRow]:
    """Aggregates final-validate accuracy per (encoder, augmentation) over the finished seeds.

    Args:
        rows: Per-run rows; only those whose finetune and final-validate runs finished count.

    Returns:
        One row per (encoder, augmentation) with at least one finished seed, in first-seen order.
        The standard deviation is the sample one (NaN for a single seed) and the standard error
        is that deviation over the square root of the seed count.
    """
    accuracies: dict[tuple[str, str], list[float]] = {}
    for row in rows:
        if (
            row["finetune_state"] == "finished"
            and row["final_validate_state"] == "finished"
        ):
            accuracies.setdefault((row["encoder"], row["augmentation"]), []).append(
                row["final_validate_val_acc"]
            )
    summary: list[SummaryRow] = []
    for (encoder, augmentation), values in accuracies.items():
        count = len(values)
        mean = sum(values) / count
        std = (
            math.sqrt(sum((value - mean) ** 2 for value in values) / (count - 1))
            if count > 1
            else float("nan")
        )
        summary.append(
            SummaryRow(
                encoder=encoder,
                augmentation=augmentation,
                num_seeds=count,
                mean_val_acc=mean,
                std_val_acc=std,
                sem_val_acc=std / math.sqrt(count),
            )
        )
    return summary


def spurion_differences(summary: Sequence[SummaryRow]) -> list[DifferenceRow]:
    """Spurion minus no-spurion mean accuracy per augmentation present for both encoders.

    Args:
        summary: Rows from `summarise`.

    Returns:
        One row per augmentation; the standard error combines the two arms' standard errors in
        quadrature, treating the arms as independent.
    """
    by_key = {(row["encoder"], row["augmentation"]): row for row in summary}
    differences: list[DifferenceRow] = []
    for encoder, augmentation in by_key:
        if (
            encoder != SPURION_ENCODER
            or (NO_SPURION_ENCODER, augmentation) not in by_key
        ):
            continue
        with_spurion = by_key[(encoder, augmentation)]
        without_spurion = by_key[(NO_SPURION_ENCODER, augmentation)]
        differences.append(
            DifferenceRow(
                augmentation=augmentation,
                difference=with_spurion["mean_val_acc"]
                - without_spurion["mean_val_acc"],
                sem_difference=math.hypot(
                    with_spurion["sem_val_acc"], without_spurion["sem_val_acc"]
                ),
            )
        )
    return differences


def _summary_value(run: Run | None, key: str) -> float:
    """A run's final summary value of a metric, or NaN when absent."""
    if run is None or run.summary.get(key) is None:
        return float("nan")
    return float(run.summary[key])


def collect_rows(
    api: wandb.Api,
    project: str,
    arms: dict[str, dict[str, str]],
    seeds: Sequence[int],
    finetune_name_template: str,
    final_validate_name_template: str,
) -> list[FinetuneRow]:
    """Builds one row per (arm, seed) from the WandB runs of the two finetune stages.

    Args:
        api: Authenticated WandB API.
        project: WandB project holding the runs.
        arms: Finetune arm name to its `encoder` and `augmentation` labels.
        seeds: Finetune seeds.
        finetune_name_template: Finetune display name with `{variant}` and `{seed}` fields.
        final_validate_name_template: Final-validate display name with the same fields.

    Returns:
        The rows, arms in the given order and seeds ascending within an arm.
    """
    rows: list[FinetuneRow] = []
    for (aug_point, arm), seed in product(arms.items(), seeds):
        finetune = pick_run(
            list(
                api.runs(
                    project,
                    filters={
                        "display_name": finetune_name_template.format(
                            variant=aug_point, seed=seed
                        )
                    },
                )
            )
        )
        final_validate = pick_run(
            list(
                api.runs(
                    project,
                    filters={
                        "display_name": final_validate_name_template.format(
                            variant=aug_point, seed=seed
                        )
                    },
                )
            )
        )
        rows.append(
            FinetuneRow(
                aug_point=aug_point,
                encoder=arm["encoder"],
                augmentation=arm["augmentation"],
                seed=seed,
                finetune_state="missing" if finetune is None else finetune.state,
                final_validate_state="missing"
                if final_validate is None
                else final_validate.state,
                final_validate_val_acc=_summary_value(
                    final_validate, FINETUNE_ACCURACY_KEY
                ),
            )
        )
    return rows


def main() -> None:
    """CLI entry point: writes the finetune results CSV of the augmentation sweep."""
    parser = argparse.ArgumentParser(
        description="Collect augmentation-sweep finetune results into a CSV."
    )
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="The augmentation sweep workflow config.",
    )
    parser.add_argument("--finetune-name-template", type=str, required=True)
    parser.add_argument("--final-validate-name-template", type=str, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Per-run CSV.")
    parser.add_argument(
        "--summary-output", type=Path, required=True, help="Per-arm summary CSV."
    )
    parser.add_argument(
        "--difference-output", type=Path, required=True, help="Spurion difference CSV."
    )
    args = parser.parse_args()

    config = cast(
        "dict[str, object]",
        OmegaConf.to_container(OmegaConf.load(args.config), resolve=True),
    )
    rows = collect_rows(
        wandb.Api(),
        cast("str", config["project_name"]),
        cast("dict[str, dict[str, str]]", config["finetune_arms"]),
        cast("list[int]", config["seeds"]),
        args.finetune_name_template,
        args.final_validate_name_template,
    )
    summary = summarise(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for path, records in (
        (args.output, rows),
        (args.summary_output, summary),
        (args.difference_output, spurion_differences(summary)),
    ):
        pd.DataFrame.from_records(cast("list[dict[str, object]]", records)).to_csv(
            path, index=False
        )


if __name__ == "__main__":
    main()
