"""Dataset/DataModule pair for top-tagging reference dataset (arXiv:1902.09914).

Expects one `.h5` file per split, converted from the raw pandas-HDFStore files
(https://syncandshare.desy.de/index.php/s/llbX3zpLhazgPJ6). For N jets with 200 constituent
slots each, a file holds these datasets:

- `csts`: float32, shape (N, 200, 4); constituent 4-momenta [E, px, py, pz], zero-padded.
- `mask`: bool, shape (N, 200); True for a constituent, False for a padded slot.
- `labels`: int64, shape (N,); 0 is QCD, 1 is top.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import TypedDict, cast

import h5py
import torch as th
from lightning import LightningDataModule
from ml_utils.h5_utils import load_fixed_datasets
from ml_utils.utils import exists
from torch import Tensor
from torch.utils.data import DataLoader, Dataset
from typing_extensions import override

from .part_feature_dataset import (
    ParTBatch,
    ScalarFeatureMode,
    compute_delta_phi,
    compute_single_features,
    regulate_mass,
)

JETS_NAMES: tuple[str, ...] = ("jet_pt", "jet_eta", "jet_phi", "jet_mass", "n_csts")
LABEL_NAMES: tuple[str, ...] = ("qcd", "top")

# Numerical stability for pt/eta/phi.
_EPS = 1e-6


def _eta_phi_pt(cartesian: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Derives (eta, phi, pt) from Cartesian (..., 4) [E, px, py, pz] vectors.

    Safe at padded, all-zero entries (returns eta = phi = pt = 0 there rather
    than propagating a division-by-zero NaN).
    """
    px, py, pz = cartesian[..., 1], cartesian[..., 2], cartesian[..., 3]
    momentum_magnitude = th.linalg.vector_norm(cartesian[..., 1:], dim=-1).clamp(
        min=_EPS
    )
    eta = th.atanh((pz / momentum_magnitude).clamp(-1 + _EPS, 1 - _EPS))
    phi = th.atan2(py, px)
    pt = th.linalg.vector_norm(th.stack([px, py], dim=-1), dim=-1)
    return eta, phi, pt


class _RawSample(TypedDict):
    """One jet's raw, un-featurised data - what `TopTagDataset.__getitem__`
    returns; `collate_toptag_batch` turns a batch of these into a `ParTBatch`.
    """

    csts: Tensor
    mask: Tensor
    labels: Tensor


class TopTagDataset(Dataset):
    """Loads a top-tagging split's raw arrays into memory and exposes per-jet
    `__getitem__` access; `collate_toptag_batch` computes the ParT features.
    """

    # Features are computed per mini-batch so that only the compact raw arrays
    # stay in memory for the whole split.
    def __init__(self, h5_path: Path, limit_samples: int | None = None) -> None:
        """Constructs the dataset, eagerly loading the raw arrays.

        Args:
            h5_path: Path to one top-tagging `.h5` split file holding the `csts`,
                `mask` and `labels` datasets.
            limit_samples: Number of leading rows to load. None loads every
                row in the file.
        """
        super().__init__()
        with h5py.File(h5_path, "r") as h5_file:
            n_rows = cast(h5py.Dataset, h5_file["labels"]).shape[0]
            n_rows = n_rows if limit_samples is None else min(n_rows, limit_samples)

            self._csts = th.from_numpy(
                load_fixed_datasets(0, n_rows, h5_file, "csts")
            ).float()
            self._mask = th.from_numpy(
                load_fixed_datasets(0, n_rows, h5_file, "mask")
            ).bool()
            self._labels = th.from_numpy(
                load_fixed_datasets(0, n_rows, h5_file, "labels")
            ).long()

    def __len__(self) -> int:
        return self._labels.shape[0]

    def __getitem__(self, idx: int) -> _RawSample:
        return _RawSample(
            csts=self._csts[idx], mask=self._mask[idx], labels=self._labels[idx]
        )


def compute_toptag_part_batch(
    csts: Tensor, mask: Tensor, labels: Tensor, scalar_feature_mode: ScalarFeatureMode
) -> ParTBatch:
    """Builds ParT-style single features and lab-frame 4-momenta from a batch
    of raw Cartesian constituent 4-vectors.

    Args:
        csts: Cartesian constituent 4-vectors. Shape (batch_size, num_constituents, 4).
        mask: Real (True) vs. zero-padded (False) constituent slots. Shape
            (batch_size, num_constituents).
        labels: Per-jet top(1)/QCD(0) label. Shape (batch_size,).
        scalar_feature_mode: Forwarded to `compute_single_features`; must be
            `kinematics_only` or `angular_only`, since the dataset has only
            4-momenta and no impact parameters.

    Returns:
        A `ParTBatch` ready for `EncoderFineTunerBase`'s preprocessing.
    """
    num_constituents = csts.shape[1]
    energy = csts[..., 0]
    eta, phi, pt = _eta_phi_pt(csts)

    jet_cartesian = csts.sum(dim=1)  # zero-padding-safe: padding sums to zero
    jet_eta, jet_phi, jet_pt = _eta_phi_pt(jet_cartesian)
    jet_energy = jet_cartesian[..., 0]
    jet_mass_squared = jet_energy**2 - jet_pt**2 - jet_cartesian[..., 3] ** 2
    jet_mass = jet_mass_squared.clamp(min=0.0).sqrt()

    delta_eta = eta - jet_eta.unsqueeze(1)
    delta_phi = compute_delta_phi(phi, jet_phi.unsqueeze(1))
    jet_pt_bc = jet_pt.unsqueeze(1).expand(-1, num_constituents)
    jet_energy_bc = jet_energy.unsqueeze(1).expand(-1, num_constituents)

    tracks, csts_names = compute_single_features(
        delta_eta=delta_eta,
        delta_phi=delta_phi,
        track_pt=pt,
        track_energy=energy,
        jet_pt=jet_pt_bc,
        jet_energy=jet_energy_bc,
        scalar_feature_mode=scalar_feature_mode,
    )
    # Built in float 64 for numerical stability.
    lab_4mom = regulate_mass(csts.double()).float() * mask.unsqueeze(-1)

    jets = th.stack(
        [jet_pt, jet_eta, jet_phi, jet_mass, mask.sum(dim=1).float()], dim=-1
    )

    return ParTBatch(
        jets=jets,
        tracks=tracks,
        lab_4mom=lab_4mom,
        mask=mask,
        labels=labels,
        jets_names=list(JETS_NAMES),
        csts_names=csts_names,
        labels_names=list(LABEL_NAMES),
    )


def collate_toptag_batch(
    samples: list[Mapping[str, object]], scalar_feature_mode: ScalarFeatureMode
) -> ParTBatch:
    """Stacks a list of `_RawSample`s and computes their ParT features as one
    batch - the per-mini-batch counterpart of `compute_toptag_part_batch`.

    Bind `scalar_feature_mode` with `functools.partial` before passing this as
    a `DataLoader`'s `collate_fn`, which calls it with only `samples`.
    """
    csts = th.stack([cast(Tensor, sample["csts"]) for sample in samples], dim=0)
    mask = th.stack([cast(Tensor, sample["mask"]) for sample in samples], dim=0)
    labels = th.stack([cast(Tensor, sample["labels"]) for sample in samples], dim=0)
    return compute_toptag_part_batch(csts, mask, labels, scalar_feature_mode)


@dataclass
class TopTagDataPaths:
    """Data paths for the top-tagging reference dataset.

    Parameters:
        train_file: Path to the training split `.h5` file.
        val_file: Path to the validation split `.h5` file.
        test_file: Path to the test split `.h5` file.
        predict_file: Path to the prediction split `.h5` file. Defaults to
            `test_file` when not given.
    """

    train_file: Path
    val_file: Path
    test_file: Path
    predict_file: Path | None = None

    def __post_init__(self) -> None:
        """Defaults `predict_file` to `test_file` when not given."""
        if self.predict_file is None:
            self.predict_file = self.test_file


class TopTagDataModule(LightningDataModule):
    def __init__(
        self,
        data_paths: TopTagDataPaths,
        batch_size: int = 500,
        eval_batch_size: int | None = None,
        num_workers: int = 0,
        scalar_feature_mode: ScalarFeatureMode = "kinematics_only",
        train_limit_samples: int | None = None,
        val_limit_samples: int | None = None,
        test_limit_samples: int | None = None,
        predict_limit_samples: int | None = None,
    ) -> None:
        """Constructs the TopTagDataModule.

        Args:
            data_paths: Paths to the train/val/test/predict split `.h5` files.
            batch_size: DataLoader batch size for the train split.
            eval_batch_size: DataLoader batch size for the val/test/predict
                splits. None reuses `batch_size`.
            num_workers: Number of DataLoader worker processes.
            scalar_feature_mode: Which per-constituent scalar features to
                expose: `kinematics_only` or `angular_only`. Must match the mode
                a pretrained checkpoint was trained with, as it fixes the
                encoder's input columns.
            train_limit_samples: Number of leading rows to load for the train
                split. None loads the whole file.
            val_limit_samples: Same as `train_limit_samples` for validation.
            test_limit_samples: Same as `train_limit_samples` for test.
            predict_limit_samples: Same as `train_limit_samples` for predict.
        """
        super().__init__()
        self.data_paths = data_paths
        self.batch_size = batch_size
        self.eval_batch_size = (
            eval_batch_size if exists(eval_batch_size) else batch_size
        )
        self.num_workers = num_workers
        self._scalar_feature_mode: ScalarFeatureMode = scalar_feature_mode
        self._collate_fn = partial(
            collate_toptag_batch, scalar_feature_mode=self._scalar_feature_mode
        )
        self._train_limit_samples = train_limit_samples
        self._val_limit_samples = val_limit_samples
        self._test_limit_samples = test_limit_samples
        self._predict_limit_samples = predict_limit_samples

        # A single row is enough for single_dimension/num_discrete_features
        # introspection - no need to hold a whole split's raw arrays just
        # for this.
        val_dataset = TopTagDataset(h5_path=self.data_paths.val_file, limit_samples=1)
        self._batch = self._collate_fn([val_dataset[0]])

    @property
    def batch(self) -> ParTBatch:
        """Returns a single-jet batch, built for inspection only at construction."""
        assert exists(self._batch), "Batch is not available."
        return self._batch

    @property
    def train_limit_samples(self) -> int | None:
        """Number of leading rows the train split loads; None loads the whole file."""
        return self._train_limit_samples

    @train_limit_samples.setter
    def train_limit_samples(self, value: int | None) -> None:
        self._train_limit_samples = value

    @property
    def single_dimension(self) -> int:
        """Returns the per-constituent scalar feature dimension for inspection."""
        return len(self.batch["csts_names"])

    @property
    def num_discrete_features(self) -> None:
        """None: this dataset has no particle identification, so encoders get no ID embedding."""
        return None

    @property
    def num_classes(self) -> int:
        """Returns the number of jet classes (fixed at 2 - top vs. QCD)."""
        return 2

    def _dataloader(
        self, dataset: TopTagDataset, shuffle: bool, batch_size: int
    ) -> DataLoader:
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=self.num_workers,
            collate_fn=self._collate_fn,
        )

    @override
    def train_dataloader(self) -> DataLoader:
        dataset = TopTagDataset(
            h5_path=self.data_paths.train_file, limit_samples=self._train_limit_samples
        )
        return self._dataloader(dataset, shuffle=True, batch_size=self.batch_size)

    @override
    def val_dataloader(self) -> DataLoader:
        dataset = TopTagDataset(
            h5_path=self.data_paths.val_file, limit_samples=self._val_limit_samples
        )
        return self._dataloader(dataset, shuffle=False, batch_size=self.eval_batch_size)

    @override
    def test_dataloader(self) -> DataLoader:
        dataset = TopTagDataset(
            h5_path=self.data_paths.test_file, limit_samples=self._test_limit_samples
        )
        return self._dataloader(dataset, shuffle=False, batch_size=self.eval_batch_size)

    @override
    def predict_dataloader(self) -> DataLoader:
        predict_file = cast(Path, self.data_paths.predict_file)
        dataset = TopTagDataset(
            h5_path=predict_file, limit_samples=self._predict_limit_samples
        )
        return self._dataloader(dataset, shuffle=False, batch_size=self.eval_batch_size)
