"""Dataset adapter for cached CWRU STFT features."""

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


class CWRUFeatureDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Load one preprocessed split and apply training-fitted channel statistics."""

    def __init__(self, cache_dir: str | Path, split: str) -> None:
        if split not in ("train", "validation", "test"):
            raise ValueError(f"Unknown dataset split: {split}")

        cache_path = Path(cache_dir)
        metadata_path = cache_path / "metadata.json"
        if not metadata_path.is_file():
            raise FileNotFoundError(f"Missing preprocessing metadata: {metadata_path}")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("normalization_fit_split") != "train":
            raise ValueError("Feature normalization must be fitted on the training split.")

        split_path = cache_path / f"{split}.npz"
        if not split_path.is_file():
            raise FileNotFoundError(f"Missing cached feature split: {split_path}")
        with np.load(split_path, allow_pickle=False) as split_data:
            features = np.asarray(split_data["features"], dtype=np.float32)
            labels = np.asarray(split_data["labels"], dtype=np.int64)

        stats_path = cache_path / "normalization.npz"
        if not stats_path.is_file():
            raise FileNotFoundError(f"Missing training normalization stats: {stats_path}")
        with np.load(stats_path, allow_pickle=False) as stats_data:
            mean = np.asarray(stats_data["mean"], dtype=np.float32)
            std = np.asarray(stats_data["std"], dtype=np.float32)

        if features.ndim != 4 or labels.ndim != 1 or features.shape[0] != labels.size:
            raise ValueError("Cached features and labels have incompatible shapes.")
        if features.shape[0] == 0 or not np.isfinite(features).all():
            raise ValueError("Cached features must be non-empty and finite.")
        if np.any(labels < 0):
            raise ValueError("Cached labels must be non-negative class indices.")
        if mean.shape != (features.shape[1],) or std.shape != mean.shape:
            raise ValueError("Normalization statistics do not match feature channels.")
        if not np.isfinite(mean).all() or not np.isfinite(std).all() or np.any(std <= 0):
            raise ValueError("Normalization statistics must be finite with positive std.")

        self._features = torch.from_numpy(np.ascontiguousarray(features))
        self._labels = torch.from_numpy(np.ascontiguousarray(labels))
        self._mean = torch.from_numpy(mean[:, None, None])
        self._std = torch.from_numpy(std[:, None, None])
        self.num_classes = int(labels.max()) + 1
        self.input_shape = tuple(int(size) for size in features.shape[1:])

    def __len__(self) -> int:
        return self._labels.shape[0]

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        features = (self._features[index] - self._mean) / self._std
        return features, self._labels[index]
