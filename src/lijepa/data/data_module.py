from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from lightning import LightningDataModule
from ml_utils.utils import default, exists
from torch.utils.data import DataLoader
from typing_extensions import override

from .part_feature_dataset import (
    FeatureNames,
    JetDatasetConfig,
    ParTBatch,
    ParTFeatureIterableDataset,
    ScalarFeatureMode,
    require_track_id_names,
)
from .subjet_clustering import DEFAULT_RECLUSTER_RADIUS, ClusteringAlgorithm


@dataclass
class DataPaths:
    """Data paths for the JetClass dataset.

    Parameters:
        train_folder: Path to the parent directory containing the training data.
        val_folder: Path to the parent directory containing the validation data.
        test_folder: Path to the parent directory containing the test data.
        predict_folder: Path to the parent directory containing the prediction data.
    """

    train_folder: Path
    val_folder: Path
    test_folder: Path
    predict_folder: Path


class JetClassDataModule(LightningDataModule):
    def __init__(
        self,
        data_paths: DataPaths,
        data_config: JetDatasetConfig | None = None,
        feature_names: FeatureNames | None = None,
        num_workers: int = 0,
        max_track_length: int | None | Sequence[int | None] = None,
        scalar_feature_mode: ScalarFeatureMode = "all",
        subjet_counts: list[int] | None = None,
        recluster_algorithm: ClusteringAlgorithm = "kt",
        jet_radius: float = DEFAULT_RECLUSTER_RADIUS,
        train_limit_files: int | None = None,
        val_limit_files: int | None = None,
        test_limit_files: int | None = None,
        predict_limit_files: int | None = None,
        train_limit_samples: int | None = None,
        val_limit_samples: int | None = None,
        test_limit_samples: int | None = None,
        predict_limit_samples: int | None = None,
    ):
        """Constructs the JetClassDataModule.

        Args:
            data_paths: Folders holding the train/val/test/predict splits.
            data_config: Base dataset engine configuration shared across splits.
            feature_names: Feature-name configuration for the ParT dataset.
            num_workers: Number of DataLoader worker processes.
            max_track_length: Maximum track length as a single value (applied to
                both train and inference) or a (train, inference) pair.
            scalar_feature_mode: Which scalar features to expose.
            subjet_counts: Target exclusive-subjet counts to precompute
                assignments for on the train split. None or empty disables
                reclustering.
            recluster_algorithm: Reclustering algorithm used for RINO based augmentation.
            jet_radius: Radius passed to the jet definition when reclustering.
            train_limit_files: If set, overrides ``data_config.limit_files`` for the
                train split only, capping the number of ``.h5`` files loaded per
                class folder. None uses the base config value (all files).
            val_limit_files: Same as ``train_limit_files`` for the validation split.
            test_limit_files: Same as ``train_limit_files`` for the test split.
            predict_limit_files: Same as ``train_limit_files`` for the predict split.
            train_limit_samples: If set, overrides ``data_config.limit_samples`` for
                the train split only - a total sample-count cap, split evenly across
                class folders. Must be evenly divisible by the number of class
                folders. None uses the base config value. Combines with
                ``train_limit_files`` (files first, then samples within them).
            val_limit_samples: Same as ``train_limit_samples`` for the validation split.
            test_limit_samples: Same as ``train_limit_samples`` for the test split.
            predict_limit_samples: Same as ``train_limit_samples`` for the predict split.
        """
        super().__init__()
        if isinstance(max_track_length, int) or max_track_length is None:
            max_track_length = (max_track_length, max_track_length)
        else:
            max_track_length = tuple(max_track_length)
        assert isinstance(max_track_length, tuple)

        self.data_paths = data_paths
        self.data_config = default(data_config, JetDatasetConfig())
        self.feature_names = default(feature_names, FeatureNames())
        self.num_workers = num_workers
        self._scalar_feature_mode: ScalarFeatureMode = scalar_feature_mode
        self._subjet_counts = subjet_counts
        self._recluster_algorithm: ClusteringAlgorithm = recluster_algorithm
        self._jet_radius = jet_radius
        self._train_limit_files = train_limit_files
        self._val_limit_files = val_limit_files
        self._test_limit_files = test_limit_files
        self._predict_limit_files = predict_limit_files
        self._train_limit_samples = train_limit_samples
        self._val_limit_samples = val_limit_samples
        self._test_limit_samples = test_limit_samples
        self._predict_limit_samples = predict_limit_samples
        self._max_train_track_length, self._max_inference_track_length = (
            max_track_length
        )

        # Initialize the validation dataset and batch for inspection
        val_dataset = ParTFeatureIterableDataset(
            folder_paths=list(self.data_paths.val_folder.glob("*")),
            config=self._config_with_limits(
                self._val_limit_files, self._val_limit_samples
            ),
            feature_names=self.feature_names,
            max_track_length=self._max_inference_track_length,
            scalar_feature_mode=self._scalar_feature_mode,
        )
        self._batch = next(iter(val_dataset))

    def _config_with_limits(
        self, limit_files: int | None, limit_samples: int | None
    ) -> JetDatasetConfig:
        """Returns the base config, overriding limit_files/limit_samples when given."""
        overrides: dict[str, int] = {}
        if limit_files is not None:
            overrides["limit_files"] = limit_files
        if limit_samples is not None:
            overrides["limit_samples"] = limit_samples
        if not overrides:
            return self.data_config
        return replace(self.data_config, **overrides)

    def _create_dataset(
        self,
        folder_path: Path,
        max_track_length: int | None,
        limit_files_override: int | None,
        limit_samples_override: int | None,
        include_subjet_labels: bool = False,
    ) -> ParTFeatureIterableDataset:
        return ParTFeatureIterableDataset(
            folder_paths=list(folder_path.glob("*")),
            config=self._config_with_limits(
                limit_files_override, limit_samples_override
            ),
            feature_names=self.feature_names,
            max_track_length=max_track_length,
            scalar_feature_mode=self._scalar_feature_mode,
            subjet_counts=self._subjet_counts if include_subjet_labels else None,
            recluster_algorithm=self._recluster_algorithm,
            jet_radius=self._jet_radius,
        )

    @override
    def train_dataloader(self) -> DataLoader[ParTBatch]:
        return DataLoader(
            self._create_dataset(
                self.data_paths.train_folder,
                self._max_train_track_length,
                self._train_limit_files,
                self._train_limit_samples,
                include_subjet_labels=True,
            ),
            batch_size=None,
            num_workers=self.num_workers,
        )

    @override
    def val_dataloader(self) -> DataLoader[ParTBatch]:
        return DataLoader(
            self._create_dataset(
                self.data_paths.val_folder,
                self._max_inference_track_length,
                self._val_limit_files,
                self._val_limit_samples,
            ),
            batch_size=None,
            num_workers=self.num_workers,
        )

    @override
    def test_dataloader(self) -> DataLoader[ParTBatch]:
        return DataLoader(
            self._create_dataset(
                self.data_paths.test_folder,
                self._max_inference_track_length,
                self._test_limit_files,
                self._test_limit_samples,
            ),
            batch_size=None,
            num_workers=self.num_workers,
        )

    @override
    def predict_dataloader(self) -> DataLoader[ParTBatch]:
        return DataLoader(
            self._create_dataset(
                self.data_paths.predict_folder,
                self._max_inference_track_length,
                self._predict_limit_files,
                self._predict_limit_samples,
            ),
            batch_size=None,
            num_workers=self.num_workers,
        )

    @property
    def train_limit_samples(self) -> int | None:
        """Total training jets, stratified across the class folders; None reads everything."""
        return self._train_limit_samples

    @train_limit_samples.setter
    def train_limit_samples(self, value: int | None) -> None:
        self._train_limit_samples = value

    @property
    def batch(self) -> ParTBatch:
        """Returns a batch of data from the validation dataset for inspection."""
        assert exists(self._batch), "Batch is not available."
        return self._batch

    @property
    def single_dimension(self) -> int:
        """Returns the single dimension of the features for inspection."""
        return len(self.batch["csts_names"])

    @property
    def num_discrete_features(self) -> int:
        """Returns the number of discrete features for inspection."""
        return len(require_track_id_names(self.batch))

    @property
    def num_classes(self) -> int:
        """Returns the number of classes for inspection."""
        return len(self.batch["labels_names"])
