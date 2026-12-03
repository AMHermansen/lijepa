# lijepa

Code for the paper [Lorentz symmetry in self-supervised representation learning](https://arxiv.org/abs/2611.31011v2).

Self-supervised representation learning for particle jets. Four pretraining methods share one data
pipeline and one encoder geometry, and their checkpoints are evaluated with frozen probes and
downstream finetuning:

- **LeJEPA**: Siamese encoder on independently augmented views, view-invariance loss plus a SIGReg-style
  anti-collapse regularizer.
- **RINO**: DINOv2/iBOT-style teacher/student self-distillation.
- **SSFM**: set-to-set flow matching conditioned on the pooled jet embedding.
- **GPT**: causal next-token prediction over frozen OmniJet-alpha VQ-VAE tokens, with
  optional particle-ID and impact-parameter heads.

## Architecture

Every compared model uses the same encoder depth and width:

| Encoder | Width | Blocks | Heads | Pooling head |
|---|---|---|---|---|
| L-GATr-slim (`lgatr==1.4.4`) | 96 scalar + 32 Lorentz-vector channels | 6 | 8 | class attention, 2 layers, 8 heads |
| `ScalarTransformer` (scalar-only mirror of L-GATr-slim) | 128 scalar | 6 | 8 | class attention, 2 layers, 8 heads |
| Causal `ScalarTransformer` (GPT) | 128 scalar | 6 | 8 | none: the last constituent's latent is the jet embedding |

The L-GATr encoder reads lab-frame 4-momenta and breaks Lorentz symmetry only through a beam-axis
spurion; its pooling head reads the scalar outputs plus one Minkowski invariant per vector channel.

## Installation

```bash
uv sync
```

`ml_utils` is installed from github.com/AMHermansen/ml_utils, pinned to a fixed commit in
`pyproject.toml`.

## Entry points

| Command | Purpose |
|---|---|
| `lijepa-pretrain fit` | SSL pretraining; the method is the config's `model.class_path` |
| `lijepa-finetune fit/validate` | Classifier finetuning of a pretrained encoder (JetClass, top tagging) |
| `lijepa-cwola fit` | CWoLa finetuning |
| `lijepa-fit-frozen-heads` | Linear heads on frozen pooled embeddings for every size and seed of one model |
| `lijepa-fit-converged-probe` | Converged linear/MLP probes on a pretrained checkpoint |
| `lijepa-plot-benchmark` | Metric-vs-data-size plots of the SSL finetune benchmark |
| `lijepa-collect-augmentation-finetune` | Collects the augmentation sweep's finetune results from WandB |

Configs are composed from fragments in `configs/fragments/`; every pretraining run is named in the
registry `workflow/config/pretrain_runs.yaml`.

## Workflows

All experiments run on SLURM through Snakemake:

```bash
uv run snakemake -s workflow/<workflow>.smk --workflow-profile workflow/profile/ -n  # dry run
```

| Workflow | Study |
|---|---|
| `workflow/linsep_comparison.smk` | Converged-probe accuracy of every SSL method |
| `workflow/lejepa_augmentation_sweep.smk` | LeJEPA view-augmentation regimes, L-GATr vs. transformer, with and without spurions |
| `workflow/lejepa_views_sweep.smk` | LeJEPA number of views |
| `workflow/ssl_finetune_benchmark.smk` | Finetune / frozen / scratch vs. training-set size on JetClass, CWoLa and top tagging |

### Placeholders to fill in

SLURM values in `workflow/profile/config.yaml`:

| Placeholder | Value |
|---|---|
| `YOUR_SLURM_ACCOUNT` | SLURM account |
| `YOUR_GPU_PARTITION` | partition of every GPU rule; must allow the longest rule runtime (48 h) |
| `YOUR_CPU_PARTITION` | partition of the plotting and result-collection rules (set once, under `set-resources`) |
| `YOUR_GPU_CONSTRAINT` | node-feature expression selecting GPUs with at least 24 GB of memory; `""` means no constraint |

Paths:

| Placeholder | Set in |
|---|---|
| `/path/to/jetclass/<split>` (JetClass and CWoLa input splits) | `configs/fragments/skeletons/pretrain_skeleton_jetclass.yaml`, `configs/fragments/tasks/finetune_task_jetclass.yaml`, `configs/fragments/tasks/finetune_task_cwola.yaml` |
| `/path/to/toptagging/{train,val,test}.h5` | `configs/fragments/tasks/finetune_task_toptag.yaml` |
| `/path/to/omnijet_alpha_tokenizer/tokenizer.pt` | `configs/fragments/methods/omnijet_gpt_method.yaml` |
| `/path/to/lijepa_outputs/...` (output roots) | `pretrain_root` in `workflow/config/pretrain_runs.yaml`, `finetune_root` in `workflow/config/finetune_root.yaml`, `base_output_dir` in `workflow/config/{linsep_comparison,lejepa_augmentation_sweep,ssl_finetune_benchmark}.yaml` |

The GPT runs load an OmniJet-alpha VQ-VAE tokenizer (github.com/uhh-pd-ml/omnijet_alpha) converted
once with `python -m lijepa.ssl.gpt.omnijet_checkpoint_conversion model_ckpt.ckpt tokenizer.pt`.

## Citation

```bibtex
@misc{hermansen2026lorentzsymmetryselfsupervisedrepresentation,
      title={Lorentz symmetry in self-supervised representation learning},
      author={Andreas Hermansen and Tobias Golling and Slava Voloshynovskiy},
      year={2026},
      eprint={2611.31011},
      archivePrefix={arXiv},
      primaryClass={hep-ph},
      url={https://arxiv.org/abs/2611.31011},
}
```
