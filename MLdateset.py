from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.io.matlab import MatReadError
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


@dataclass(frozen=True)
class MultiViewData:
    views: tuple[np.ndarray, ...]
    labels: np.ndarray
    view_names: tuple[str, ...]


@dataclass(frozen=True)
class Partition:
    views: tuple[np.ndarray, ...]
    labels: np.ndarray
    view_mask: np.ndarray
    label_mask: np.ndarray
    indices: np.ndarray

    def __len__(self) -> int:
        return len(self.indices)


@dataclass(frozen=True)
class DatasetSplit:
    train: Partition
    val: Partition
    test: Partition | None
    view_dims: tuple[int, ...]
    n_labels: int
    metadata: dict


def _read_mat(path: str | Path, required: tuple[str, ...]) -> dict:
    path = Path(path)
    try:
        with path.open("rb") as stream:
            data = loadmat(stream)
    except (MatReadError, ValueError, IndexError, NotImplementedError):
        raise ValueError(f"Invalid MAT file: {path.name}.") from None
    missing = [name for name in required if name not in data]
    if missing:
        raise ValueError(f"Missing MAT keys: {', '.join(missing)}.")
    return data


def load_dataset(data_path: str | Path) -> MultiViewData:
    data = _read_mat(data_path, ("X", "label"))
    labels = np.asarray(data["label"], dtype=np.float32, order="C")
    views = tuple(np.asarray(view) for view in data["X"].flat)
    if labels.ndim != 2 or not np.isin(labels, (0, 1)).all():
        raise ValueError("Labels must be a binary matrix.")
    if not views or any(view.ndim != 2 or len(view) != len(labels) for view in views):
        raise ValueError("Expected 2D views aligned with label rows.")
    if "features" in data:
        names = tuple(str(name.item()) for name in data["features"].flat)
    else:
        names = tuple(f"view_{index + 1}" for index in range(len(views)))
    if len(names) != len(views):
        raise ValueError("Expected one name per view.")
    return MultiViewData(views, labels, names)


def _mask(values: np.ndarray, shape: tuple[int, ...], name: str) -> np.ndarray:
    if values.shape != shape or not np.isin(values, (0, 1)).all():
        raise ValueError(f"{name} must be binary with shape {shape}.")
    return np.asarray(values, dtype=bool, order="C")


def _partitions(raw: MultiViewData, split: dict) -> dict:
    parts = {}
    for name in ("train", "val", "test"):
        indices = split[f"{name}_indices"].reshape(-1)
        if not np.issubdtype(indices.dtype, np.integer):
            raise ValueError(f"{name}_indices must be integers.")
        if not len(indices) or np.any(indices < 0) or np.any(indices >= len(raw.labels)):
            raise ValueError(f"Empty or out-of-range {name}_indices.")
        mask = _mask(split[f"mask_{name}"], (len(indices), len(raw.views)), f"mask_{name}")
        if not mask.any(axis=1).all():
            raise ValueError(f"{name} has a row with no observed views.")
        parts[name] = indices.astype(np.int64), mask
    all_indices = np.concatenate([indices for indices, _ in parts.values()])
    if np.unique(all_indices).size != all_indices.size:
        raise ValueError("Split indices repeat or overlap.")
    return parts


def _log_rows(view: np.ndarray, indices: np.ndarray) -> np.ndarray:
    rows = np.asarray(view[indices], dtype=np.float32, order="C")
    if not np.isfinite(rows).all():
        raise ValueError("Nonfinite descriptors.")
    if np.any(rows < 0):
        return np.copysign(np.log1p(np.abs(rows)), rows)
    return np.log1p(rows, out=rows)


def _unit_rows(rows: np.ndarray, scaler: StandardScaler) -> np.ndarray:
    rows = scaler.transform(rows)
    np.clip(rows, -8.0, 8.0, out=rows)
    rms = np.sqrt(np.mean(rows ** 2, axis=1, keepdims=True))
    rows /= np.maximum(rms, 1e-12)
    norms = np.linalg.norm(rows, axis=1, keepdims=True)
    return rows / np.maximum(norms, 1e-12)


def _rbf(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    squared_distance = left @ right.T
    squared_distance *= -2.0
    squared_distance += np.einsum("ij,ij->i", left, left)[:, None]
    squared_distance += np.einsum("ij,ij->i", right, right)[None, :]
    np.maximum(squared_distance, 0.0, out=squared_distance)
    squared_distance *= -1.0
    return np.exp(squared_distance, out=squared_distance)


def _kernel_views(raw: MultiViewData, parts: dict) -> dict:
    generator = np.random.default_rng(0)
    transformed = {name: [] for name in parts}
    train_indices, train_mask = parts["train"]
    with threadpool_limits(limits=1, user_api="blas"):
        for index, view in enumerate(raw.views):
            visible_train = train_mask[:, index]
            if not visible_train.any():
                raise ValueError(f"No training observations for {raw.view_names[index]}.")
            rows = _log_rows(view, train_indices[visible_train])
            scaler = StandardScaler(copy=False).fit(rows)
            spread = np.sqrt(scaler.var_)
            scaler.scale_ = np.maximum(spread, float(np.median(spread)) * 0.1 + 1e-9)
            train_rows = _unit_rows(rows, scaler)
            anchor_ids = generator.choice(len(train_rows), min(512, len(train_rows)), replace=False)
            anchors = train_rows[anchor_ids]
            gram = _rbf(anchors, anchors)
            np.fill_diagonal(gram, 1.0)
            spectrum, eigenvectors = np.linalg.eigh(gram)
            projection = (eigenvectors / np.sqrt(np.maximum(spectrum, 1e-6))) @ eigenvectors.T
            train_coordinates = _rbf(train_rows, anchors) @ projection
            center = train_coordinates.mean(axis=0)
            scale = max(float(np.sqrt(np.mean((train_coordinates - center) ** 2))), 1e-6)
            for name, (indices, mask) in parts.items():
                visible = mask[:, index]
                output = np.zeros((len(indices), len(center)), dtype=np.float32)
                if visible.any():
                    if name == "train":
                        coordinates = train_coordinates
                    else:
                        rows = _unit_rows(_log_rows(view, indices[visible]), scaler)
                        coordinates = _rbf(rows, anchors) @ projection
                    output[visible] = (coordinates - center) / scale
                transformed[name].append(output)
    return transformed


def load_split(raw: MultiViewData, split_path: str | Path, *, include_test: bool = True) -> DatasetSplit:
    names = ("train", "val", "test")
    required = tuple(f"{name}_indices" for name in names) + tuple(f"mask_{name}" for name in names)
    split = _read_mat(split_path, (*required, "label_M"))
    all_parts = _partitions(raw, split)
    parts = {name: info for name, info in all_parts.items() if include_test or name != "test"}
    n_labels = raw.labels.shape[1]
    train_label_mask = _mask(split["label_M"], (len(parts["train"][0]), n_labels), "label_M")
    views = _kernel_views(raw, parts)
    partitions = {}
    view_dims = tuple(view.shape[1] for view in views["train"])
    metadata = {
        "normalization": "log-standard",
        "view_names": list(raw.view_names),
        "n_raw_samples": len(raw.labels),
        "n_unassigned_samples": len(raw.labels) - sum(len(indices) for indices, _ in all_parts.values()),
        "kernel_features": {
            "method": "cosine RBF Nyström", "anchor_seed": 0, "gamma": 2.0,
            "basis": "anchor", "requested_components": 512, "components": list(view_dims),
        },
    }
    for name, (indices, view_mask) in parts.items():
        labels = raw.labels[indices]
        label_mask = train_label_mask if name == "train" else np.ones_like(labels, dtype=bool)
        labels = np.where(label_mask, labels, np.float32(0))
        partitions[name] = Partition(tuple(views[name]), labels, view_mask, label_mask, indices)
        metadata[name] = {
            "samples": len(indices),
            "view_observed_fraction": float(view_mask.mean()),
            "view_observed_counts": view_mask.sum(axis=0).tolist(),
            "label_observed_fraction": float(label_mask.mean()),
            "observed_positives": int(labels.sum()),
            "classes_with_observed_positive": int(np.count_nonzero(labels.sum(axis=0))),
        }
    return DatasetSplit(
        partitions["train"], partitions["val"], partitions.get("test"), view_dims, n_labels, metadata,
    )


def observed_label_priors(train: Partition) -> np.ndarray:
    positive = np.count_nonzero((train.labels > 0.5) & train.label_mask, axis=0)
    observed = train.label_mask.sum(axis=0)
    prevalence = (positive.sum() + 0.5) / (observed.sum() + 1.0)
    return ((positive + prevalence) / (observed + 1.0)).astype(np.float32)
