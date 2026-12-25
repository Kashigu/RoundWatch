"""Train the blinker CNN on the blinker dataset (same command here and on a remote machine).

Trains on the recordings of the "train" split and keeps the epoch that does best on the "val" split. Until there
are val recordings, --val-recordings takes some out of the training set for this run.

Writes the weights (models/blinker_cnn.pt) and a .json with the settings and the history in the
training_reports folder next to them (models/training_reports/blinker_cnn.json).

Usage:
    python -m roundwatch.blinkers.train
    python -m roundwatch.blinkers.train --val-recordings roundabout_2lane__CloudyNoon__seed202
    python -m roundwatch.blinkers.train --epochs 60 --batch 128 --workers 8
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from roundwatch.blinkers.dataset import load_samples
from roundwatch.blinkers.model import (DEFAULT_WEIGHTS, BlinkerCNN, lit_probabilities, pad_crop, pick_device,
                                       read_crop, save_model, to_tensor)
from roundwatch.paths import BLINKER_DATASET_DIR

# Constants
DEFAULT_EPOCHS, DEFAULT_BATCH, DEFAULT_LEARNING_RATE = 30, 32, 1e-3
WEIGHT_DECAY = 1e-4
BRIGHTNESS_RANGE = (0.6, 1.3)
CONTRAST_RANGE = (0.8, 1.2)
MAX_NOISE = 6.0  # standard deviation, in grey levels
MAX_FALSE_ALARM_SHARE = 0.005  # unlit crops allowed above the threshold: one false "lit" in 20 frames hides an infraction
REPORTS_FOLDER = "training_reports"  # next to the weights


class TrainingCrops(Dataset):
    """Training crops with random mirroring (also gives left blinkers), position, brightness and noise."""

    def __init__(self, samples: list[dict]) -> None:
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, float]:
        crop = read_crop(self.samples[index]["path"])
        if random.random() < 0.5:
            crop = crop[:, ::-1]
        pixels = crop.astype(np.float32)
        mean = pixels.mean()
        pixels = (pixels - mean) * random.uniform(*CONTRAST_RANGE) + mean * random.uniform(*BRIGHTNESS_RANGE)
        noise = np.random.default_rng(random.getrandbits(32)).standard_normal(pixels.shape, np.float32)
        pixels += noise * random.uniform(0.0, MAX_NOISE)
        square = pad_crop(pixels.clip(0, 255).astype(np.uint8), offset=(random.random(), random.random()))
        return to_tensor(square), float(self.samples[index]["label"] == "lit")


def split_samples(samples: list[dict], val_recordings: Sequence[str] | None) -> tuple[list[dict], list[dict]]:
    """(training samples, validation samples); test recordings are never used here."""
    usable = [sample for sample in samples if sample["split"] != "test"]
    if val_recordings:
        unknown = set(val_recordings) - {sample["recording"] for sample in usable}
        if unknown:
            raise SystemExit(f"not a train or val recording of the dataset: {', '.join(sorted(unknown))}")
        val = [sample for sample in usable if sample["recording"] in val_recordings]
    else:
        val = [sample for sample in usable if sample["split"] == "val"]
    val_names = {sample["recording"] for sample in val}
    train = [sample for sample in usable if sample["split"] == "train" and sample["recording"] not in val_names]
    for name, part in (("training", train), ("validation", val)):
        if len({sample["label"] for sample in part}) < 2:
            raise SystemExit(f"the {name} set needs lit and unlit crops, it has {len(part)} crops "
                             f"(add recordings, or pick some with --val-recordings)")
    return train, val


def is_lit(samples: list[dict]) -> np.ndarray:
    return np.array([sample["label"] == "lit" for sample in samples])


def choose_threshold(probabilities: np.ndarray, lit: np.ndarray) -> float:
    """The lowest probability (at least 0.5) that keeps false alarms within MAX_FALSE_ALARM_SHARE."""
    unlit = np.sort(probabilities[~lit])[::-1]
    allowed = int(MAX_FALSE_ALARM_SHARE * len(unlit))
    return max(0.5, min(0.999, float(unlit[allowed]) + 1e-4))  # the first false alarm that is not allowed


def log_loss(probabilities: np.ndarray, lit: np.ndarray) -> float:
    """Loss with lit and unlit crops weighing the same."""
    clipped = probabilities.clip(1e-6, 1 - 1e-6)
    return float(-(np.log(clipped[lit]).mean() + np.log(1 - clipped[~lit]).mean()) / 2)


def train(train_samples: list[dict], val_samples: list[dict], args: argparse.Namespace) -> dict:
    """Train, save the best epoch to args.out, and return what is written to the .json."""
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = pick_device(args.device)
    use_half_precision = device.type == "cuda"
    train_lit, val_lit = is_lit(train_samples), is_lit(val_samples)
    val_paths = [sample["path"] for sample in val_samples]
    loader = DataLoader(TrainingCrops(train_samples), batch_size=args.batch, shuffle=True, num_workers=args.workers,
                        pin_memory=use_half_precision, persistent_workers=args.workers > 0,
                        drop_last=len(train_samples) > args.batch)

    model = BlinkerCNN().to(device)
    unlit_per_lit = torch.tensor((~train_lit).sum() / train_lit.sum(), dtype=torch.float32, device=device)
    loss_function = nn.BCEWithLogitsLoss(pos_weight=unlit_per_lit)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=WEIGHT_DECAY)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, args.learning_rate, total_steps=args.epochs * len(loader))
    scaler = torch.amp.GradScaler(device.type, enabled=use_half_precision)

    history: list[dict] = []
    best: dict = {}
    for epoch in range(1, args.epochs + 1):
        started_at = time.time()
        model.train()
        losses = []
        for images, labels in loader:
            images, labels = images.to(device, non_blocking=True), labels.float().to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=use_half_precision):
                loss = loss_function(model(images), labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            schedule.step()
            losses.append(loss.item())

        probabilities = lit_probabilities(model, val_paths, device)
        threshold = choose_threshold(probabilities, val_lit)
        record = {"epoch": epoch, "train_loss": round(float(np.mean(losses)), 4),
                  "val_loss": round(log_loss(probabilities, val_lit), 4), "threshold": round(threshold, 4),
                  "val_lit_found": round(float((probabilities[val_lit] >= threshold).mean()), 4),
                  "val_false_alarms": round(float((probabilities[~val_lit] >= threshold).mean()), 4)}
        history.append(record)
        is_best = not best or record["val_loss"] < best["val_loss"]
        if is_best:
            best = record
            save_model(args.out, model, threshold)
        print(f"[train] epoch {epoch:3}/{args.epochs} | loss {record['train_loss']:.3f} | val loss "
              f"{record['val_loss']:.3f} | lit found {record['val_lit_found']:.1%} | false alarms "
              f"{record['val_false_alarms']:.2%} | {time.time() - started_at:.0f} s{'  *best' if is_best else ''}",
              flush=True)

    return {"best": best,
            "train_recordings": sorted({sample["recording"] for sample in train_samples}),
            "val_recordings": sorted({sample["recording"] for sample in val_samples}),
            "train_crops": {"lit": int(train_lit.sum()), "unlit": int((~train_lit).sum())},
            "val_crops": {"lit": int(val_lit.sum()), "unlit": int((~val_lit).sum())},
            "settings": {"epochs": args.epochs, "batch": args.batch, "learning_rate": args.learning_rate,
                         "seed": args.seed, "device": str(device)},
            "history": history}


def report_path(weights: Path) -> Path:
    """Where the .json of these weights goes."""
    return weights.parent / REPORTS_FOLDER / f"{weights.stem}.json"


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, default=BLINKER_DATASET_DIR)
    parser.add_argument("--val-recordings", nargs="+", default=None, help="use these instead of the val split")
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--batch", type=int, default=DEFAULT_BATCH)
    parser.add_argument("--learning-rate", type=float, default=DEFAULT_LEARNING_RATE)
    parser.add_argument("--workers", type=int, default=0, help="processes that load images (each one uses RAM)")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:1 ...")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=DEFAULT_WEIGHTS)
    args = parser.parse_args(argv)

    train_samples, val_samples = split_samples(load_samples(args.dataset), args.val_recordings)
    print(f"[train] {len(train_samples)} training crops, {len(val_samples)} validation crops, "
          f"device {pick_device(args.device)}", flush=True)
    report = train(train_samples, val_samples, args)
    report_file = report_path(args.out)
    report_file.parent.mkdir(parents=True, exist_ok=True)
    report_file.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[train] best epoch {report['best']['epoch']} -> {args.out}")


if __name__ == "__main__":
    main()
