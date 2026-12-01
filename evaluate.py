import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch

from MLdateset import load_dataset, load_split
from model import LGIMVML


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET = "corel5k_six_view"


class ArgumentParser(argparse.ArgumentParser):
    def error(self, message):
        self.exit(2, f"Error: {message}\n")


def run_cli(main):
    try:
        main()
    except OSError as error:
        message = error.strerror or str(error)
        if error.filename:
            message = f"{message}: {Path(error.filename).name}"
        sys.exit(f"Error: {message}")
    except (ValueError, RuntimeError, KeyError) as error:
        message = str(error).splitlines()[0] if str(error) else type(error).__name__
        sys.exit(f"Error: {message}")


def add_run_arguments(parser):
    parser.add_argument("--dataset")
    parser.add_argument("--data", type=Path)
    parser.add_argument("--index", "--split", dest="index", type=Path)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--label-missing-rate", type=float)
    parser.add_argument("--feature-missing-rate", type=float)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--threads", type=int, default=1)


def resolve_run_arguments(args, checkpoint=None):
    defaults = checkpoint or {}
    args.seed = defaults.get("seed", 1) if args.seed is None else args.seed
    if args.dataset is None:
        args.dataset = args.data.stem if args.data else defaults.get("dataset", DEFAULT_DATASET)
    if args.dataset in ("", ".", "..") or "/" in args.dataset or "\\" in args.dataset:
        raise ValueError("Invalid dataset name.")
    for option in ("label_missing_rate", "feature_missing_rate"):
        rate = getattr(args, option)
        if rate is None:
            rate = defaults.get(option, 0.5)
        if not 0 <= rate <= 1:
            raise ValueError(f"--{option.replace('_', '-')} must be in [0, 1].")
        setattr(args, option, rate)
    if args.data is None:
        args.data = PROJECT_ROOT / "data" / f"{args.dataset}.mat"
    if args.index is None:
        filename = (
            f"{args.dataset}_label_missing_rate_{args.label_missing_rate}"
            f"_feature_missing_rate_{args.feature_missing_rate}_seed_{args.seed}.mat"
        )
        args.index = PROJECT_ROOT / "Index" / args.dataset / filename


def run_directory(args) -> Path:
    rates = f"label_{args.label_missing_rate}_feature_{args.feature_missing_rate}"
    return Path("runs") / args.dataset / rates / f"seed_{args.seed}"


def _top_k_auc(ranked_labels: np.ndarray, ranked_known: np.ndarray) -> float:
    positives = np.cumsum(ranked_labels.sum(axis=0), dtype=np.float64)
    negatives = np.cumsum((ranked_known & ~ranked_labels).sum(axis=0), dtype=np.float64)
    if positives[-1] == 0 or negatives[-1] == 0:
        return float("nan")
    tpr = positives / positives[-1]
    fpr = negatives / negatives[-1]
    span = fpr[-1] - fpr[0]
    if span == 0:
        return float("nan")
    return float(np.dot(np.diff(fpr), (tpr[:-1] + tpr[1:]) / 2) / span)


def _ranking_errors(
    scores: np.ndarray, positives: np.ndarray, negatives: np.ndarray
) -> float:
    reverse_order = np.zeros(len(scores), dtype=np.float64)
    for row, (score, positive, negative) in enumerate(zip(scores, positives, negatives)):
        pos_scores = score[positive]
        neg_scores = score[negative]
        if pos_scores.size and neg_scores.size:
            comparisons = neg_scores[:, None] - pos_scores[None, :]
            reverse_order[row] = (comparisons >= 0).mean()
    return float(reverse_order.mean())


def evaluate(
    y_true: np.ndarray,
    y_score: np.ndarray,
    label_mask: np.ndarray | None = None,
    threshold: float = 0.5,
) -> dict[str, float]:
    y_true = np.asarray(y_true)
    scores = np.asarray(y_score)
    if y_true.shape != scores.shape or scores.ndim != 2 or not scores.size:
        raise ValueError("Labels and scores must be matching, nonempty matrices.")
    known = np.ones(y_true.shape, dtype=bool) if label_mask is None else np.asarray(label_mask, dtype=bool)
    if known.shape != scores.shape or not known.any():
        raise ValueError("Invalid or empty label mask.")
    if not np.isin(y_true[known], (0, 1)).all() or not np.isfinite(scores[known]).all():
        raise ValueError("Expected binary labels and finite scores.")
    labels = (y_true == 1) & known
    scored_rows = known.any(axis=1)
    labels = labels[scored_rows]
    known = known[scored_rows]
    scores = np.where(known, scores[scored_rows], -np.inf)
    negatives = known & ~labels
    predicted = (scores > threshold) & known

    order = scores.argsort(axis=1)[:, ::-1]
    ranked_labels = np.take_along_axis(labels, order, axis=1)
    ranked_known = np.take_along_axis(known, order, axis=1)
    rank = np.arange(1, scores.shape[1] + 1)
    positive_count = labels.sum(axis=1)
    precision = (ranked_labels.cumsum(axis=1) * ranked_labels / rank).sum(axis=1)
    average_precision = (precision / np.maximum(positive_count, 1)).mean()
    coverage = ((ranked_labels * rank).max(axis=1).mean() - 1) / scores.shape[1]
    ranking_loss = _ranking_errors(scores, labels, negatives)

    numerator = 2 * (predicted & labels).sum(axis=0)
    denominator = predicted.sum(axis=0) + labels.sum(axis=0)
    macro_f1 = (numerator / np.maximum(denominator, 1)).mean()
    micro_f1 = numerator.sum() / max(denominator.sum(), 1)
    results = {
        "1-HL": float(np.count_nonzero((predicted == labels) & known) / known.sum()),
        "1-OE": float(labels[np.arange(len(labels)), scores.argmax(axis=1)].mean()),
        "1-Cov": float(1 - coverage),
        "1-RL": 1 - ranking_loss,
        "AP": float(average_precision),
        "AUC": _top_k_auc(ranked_labels, ranked_known),
        "Macro-F1": float(macro_f1),
        "Micro-F1": float(micro_f1),
    }
    return results


def write_json(path: Path, data: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


def initialize_device(threads: int, requested_device: str) -> torch.device:
    if threads < 1:
        raise ValueError("--threads must be positive.")
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    if requested_device == "auto":
        requested_device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        device = torch.device(requested_device)
    except RuntimeError:
        raise ValueError(f"Invalid device: {requested_device}.") from None
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable.")
        index = 0 if device.index is None else device.index
        if index >= torch.cuda.device_count():
            raise RuntimeError(f"CUDA device unavailable: cuda:{index}.")
        device = torch.device("cuda", index)
    return device


class TensorPartition:
    def __init__(self, partition, device: torch.device):
        self.views = tuple(torch.from_numpy(view).to(device) for view in partition.views)
        self.view_mask = torch.from_numpy(partition.view_mask).to(device)
        self.targets = torch.from_numpy(partition.labels).to(device)
        self.label_mask = torch.from_numpy(partition.label_mask).to(device)

    def batches(self, batch_size: int, *, shuffle: bool = False):
        if not shuffle:
            for start in range(0, len(self.targets), batch_size):
                yield self._batch(slice(start, start + batch_size))
            return
        indices = torch.randperm(len(self.targets), device=self.targets.device)
        for selection in indices.split(batch_size):
            yield self._batch(selection)

    def _batch(self, selection):
        return (tuple(view[selection] for view in self.views), self.view_mask[selection],
                self.targets[selection], self.label_mask[selection])


@torch.inference_mode()
def predict_partition(model, partition: TensorPartition, batch_size: int) -> np.ndarray:
    model.eval()
    scores = [
        model(views, view_mask)["logits"].sigmoid().cpu().numpy()
        for views, view_mask, _, _ in partition.batches(batch_size)
    ]
    return np.concatenate(scores)


def partition_metrics(partition: TensorPartition, scores: np.ndarray) -> dict:
    return evaluate(partition.targets.cpu().numpy(), scores,
                    label_mask=partition.label_mask.cpu().numpy())


def score_partition(model, partition: TensorPartition, batch_size: int) -> dict:
    return partition_metrics(partition, predict_partition(model, partition, batch_size))


def load_checkpoint(path: Path) -> dict:
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    except (EOFError, pickle.UnpicklingError, RuntimeError):
        raise ValueError(f"Invalid checkpoint: {path.name}.") from None
    required = {"model", "seed", "best_epoch", "validation", "batch_size"}
    if not isinstance(checkpoint, dict) or not required <= checkpoint.keys():
        raise ValueError(f"Invalid checkpoint: {path.name}.")
    return checkpoint


def main():
    parser = ArgumentParser(description="Evaluate LGRL.")
    add_run_arguments(parser)
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    device = initialize_device(args.threads, args.device)
    if args.checkpoint is None:
        resolve_run_arguments(args)
        args.checkpoint = run_directory(args) / "best.pt"
        checkpoint = load_checkpoint(args.checkpoint)
    else:
        checkpoint = load_checkpoint(args.checkpoint)
        resolve_run_arguments(args, checkpoint)
    if args.out is None:
        args.out = args.checkpoint.with_name("test.json")

    split = load_split(load_dataset(args.data), args.index)
    model = LGIMVML(split.view_dims, split.n_labels).to(device)
    model.load_state_dict(checkpoint["model"])
    partition = TensorPartition(split.test, device)
    report = {
        "dataset": args.dataset,
        "seed": args.seed,
        "selected_epoch": checkpoint["best_epoch"],
        "checkpoint_validation": checkpoint["validation"],
        "data": args.data.name,
        "index": args.index.name,
        "test": score_partition(model, partition, checkpoint["batch_size"]),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, report)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    run_cli(main)
