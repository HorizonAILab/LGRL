import copy
import csv
import math
import platform
import random
import time
from pathlib import Path

import numpy as np
import torch

from evaluate import (
    ArgumentParser,
    TensorPartition,
    add_run_arguments,
    initialize_device,
    resolve_run_arguments,
    run_cli,
    run_directory,
    score_partition,
    write_json,
)
from MLdateset import load_dataset, load_split, observed_label_priors
from model import LGIMVML
from myloss import LGIMVMLLoss


LEARNING_RATE = 2.5e-3
WEIGHT_DECAY = 0.01
EMA_DECAY = 0.97


def write_checkpoint(path: Path, data: dict) -> None:
    temporary = path.with_suffix(".tmp")
    torch.save(data, temporary)
    temporary.replace(path)


@torch.no_grad()
def update_average(average, model, decay: float) -> None:
    for target, source in zip(average.parameters(), model.parameters(), strict=True):
        target.lerp_(source, 1 - decay)


def fit(args, split, device) -> None:
    started = time.perf_counter()
    train = TensorPartition(split.train, device)
    validation = TensorPartition(split.val, device)
    model = LGIMVML(split.view_dims, split.n_labels).to(device)
    model.initialize_prior(torch.from_numpy(observed_label_priors(split.train)).to(device))
    loss = LGIMVMLLoss(split.n_labels).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY,
    )
    averaged = copy.deepcopy(model).requires_grad_(False)
    steps_per_epoch = math.ceil(len(split.train.labels) / args.batch_size)
    warmup = 2 * steps_per_epoch
    cosine_steps = max(1, args.epochs * steps_per_epoch - warmup)
    steps = 0
    history = []
    best_ap, best_epoch = -math.inf, 0
    best_metrics = {}

    print(f"LGRL: dataset={args.dataset} seed={args.seed} device={device} epochs={args.epochs}", flush=True)
    for epoch in range(1, args.epochs + 1):
        epoch_start = time.perf_counter()
        model.train()
        loss_sum = torch.zeros((), device=device)
        for views, view_mask, targets, label_mask in train.batches(args.batch_size, shuffle=True):
            cosine_position = min(1.0, max(0.0, (steps - warmup) / cosine_steps))
            lr_factor = min(1.0, (steps + 1) / warmup) * (
                0.15 + 0.85 * (1 + math.cos(math.pi * cosine_position)) / 2
            )
            optimizer.param_groups[0]["lr"] = LEARNING_RATE * lr_factor
            optimizer.zero_grad(set_to_none=True)
            outputs = model(views, view_mask, auxiliary=True)
            batch_loss = loss(outputs, views, view_mask, targets, label_mask)
            batch_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0, error_if_nonfinite=True)
            optimizer.step()
            steps += 1
            update_average(averaged, model, min(EMA_DECAY, (steps - 1) / (steps + 1)))
            loss_sum += batch_loss.detach()

        metrics = score_partition(averaged, validation, args.batch_size)
        improved = metrics["AP"] > best_ap
        if improved:
            best_ap, best_epoch, best_metrics = metrics["AP"], epoch, metrics
            write_checkpoint(args.out / "best.pt", {
                "model": averaged.state_dict(),
                "dataset": args.dataset,
                "seed": args.seed,
                "label_missing_rate": args.label_missing_rate,
                "feature_missing_rate": args.feature_missing_rate,
                "best_epoch": best_epoch,
                "validation": best_metrics,
                "batch_size": args.batch_size,
            })
        history.append({
            "epoch": epoch,
            "loss": float(loss_sum.cpu()) / steps_per_epoch,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "seconds": round(time.perf_counter() - epoch_start, 3),
            **metrics,
        })
        print(
            f"{epoch:03d} loss={history[-1]['loss']:.4f} val_AP={metrics['AP']:.5f} "
            f"val_AUC={metrics['AUC']:.5f} {history[-1]['seconds']:.2f}s"
            + (" *" if improved else ""),
            flush=True,
        )
        if args.patience and epoch - best_epoch >= args.patience:
            break

    with (args.out / "history.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    write_json(args.out / "validation.json", {
        "dataset_name": args.dataset,
        "seed": args.seed,
        "epochs_requested": args.epochs,
        "epochs_run": len(history),
        "best_epoch": best_epoch,
        "validation": best_metrics,
        "dataset": split.metadata,
        "data_file": args.data.name,
        "index_file": args.index.name,
        "runtime": {
            "device": str(device),
            "torch": str(torch.__version__),
            "python": platform.python_version(),
            "threads": args.threads,
            "batch_size": args.batch_size,
        },
        "train_seconds": round(time.perf_counter() - started, 2),
    })


def main():
    parser = ArgumentParser(description="Train LGRL.")
    add_run_arguments(parser)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()
    for option in ("batch_size", "epochs", "threads"):
        if getattr(args, option) < 1:
            parser.error(f"--{option.replace('_', '-')} must be positive.")
    if args.patience < 0:
        parser.error("--patience must be nonnegative.")
    resolve_run_arguments(args)
    if args.out is None:
        args.out = run_directory(args)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = initialize_device(args.threads, args.device)
    split = load_split(load_dataset(args.data), args.index, include_test=False)
    args.out.mkdir(parents=True, exist_ok=True)
    fit(args, split, device)


if __name__ == "__main__":
    run_cli(main)
