"""The blinker CNN: one crop of a car in, the probability that its blinker lamp is lit out.

A lit lamp is often only 5-15 pixels, so crops are padded to the input size, never shrunk to it (only the
few larger than INPUT_SIZE_PX are). The network ends in a global *max* pool: one small lit spot anywhere in
the crop is enough, however much of the crop is just car and road.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import torch
from torch import nn

from roundwatch.paths import MODELS_DIR

# Constants
DEFAULT_WEIGHTS = MODELS_DIR / "blinker_cnn_faint_seed2.pt"  # best validation scores of the trained variants
TRAINED_WEIGHTS = MODELS_DIR / "blinker_cnn.pt"  # where train.py writes, so that it never replaces the ones in use
INPUT_SIZE_PX = 384  # 96 % of the dataset's crops fit without shrinking
PADDING_VALUE = 114  # grey
BLOCK_CHANNELS = (16, 32, 64, 96, 128)  # each block halves the resolution
DROPOUT = 0.2
PREDICT_BATCH = 64


class BlinkerCNN(nn.Module):
    """Five small convolution blocks, global max pool, one output (logit of "lit")."""

    def __init__(self, block_channels: Sequence[int] = BLOCK_CHANNELS) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        channels_in = 3
        for channels_out in block_channels:
            layers += [nn.Conv2d(channels_in, channels_out, 3, padding=1, bias=False), nn.BatchNorm2d(channels_out),
                       nn.ReLU(inplace=True), nn.MaxPool2d(2)]
            channels_in = channels_out
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Sequential(nn.AdaptiveMaxPool2d(1), nn.Flatten(), nn.Dropout(DROPOUT),
                                        nn.Linear(channels_in, 1))

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """uint8 BGR images (batch, 3, height, width) -> logits (batch,)."""
        return self.classifier(self.features(images.float() / 127.5 - 1.0)).squeeze(1)


def pad_crop(crop: np.ndarray, offset: tuple[float, float] = (0.5, 0.5)) -> np.ndarray:
    """The BGR crop on a grey INPUT_SIZE_PX square; ``offset`` (0-1, 0-1) places it, (0.5, 0.5) = centred."""
    longest_side = max(crop.shape[:2])
    if longest_side > INPUT_SIZE_PX:
        scale = INPUT_SIZE_PX / longest_side
        size = (max(1, int(crop.shape[1] * scale)), max(1, int(crop.shape[0] * scale)))
        crop = cv2.resize(crop, size, interpolation=cv2.INTER_AREA)
    height, width = crop.shape[:2]
    left, top = int((INPUT_SIZE_PX - width) * offset[0]), int((INPUT_SIZE_PX - height) * offset[1])
    square = np.full((INPUT_SIZE_PX, INPUT_SIZE_PX, 3), PADDING_VALUE, np.uint8)
    square[top:top + height, left:left + width] = crop
    return square


def to_tensor(square: np.ndarray) -> torch.Tensor:
    """(height, width, 3) image -> (3, height, width) tensor."""
    return torch.from_numpy(square.transpose(2, 0, 1).copy())


def read_crop(path: Path) -> np.ndarray:
    crop = cv2.imread(str(path))
    if crop is None:
        raise FileNotFoundError(path)
    return crop


def pick_device(name: str = "auto") -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


@torch.no_grad()
def lit_probabilities(model: BlinkerCNN, paths: Sequence[Path], device: torch.device) -> np.ndarray:
    """Probability of "lit" for each crop file."""
    model.eval()
    probabilities = []
    for start in range(0, len(paths), PREDICT_BATCH):
        batch = torch.stack([to_tensor(pad_crop(read_crop(path))) for path in paths[start:start + PREDICT_BATCH]])
        probabilities.append(torch.sigmoid(model(batch.to(device))).cpu().numpy())
    return np.concatenate(probabilities) if probabilities else np.zeros(0, np.float32)


def save_model(path: Path, model: BlinkerCNN, threshold: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"weights": model.state_dict(), "threshold": threshold, "input_size_px": INPUT_SIZE_PX}, path)


def load_model(path: Path = DEFAULT_WEIGHTS, device: torch.device | None = None) -> tuple[BlinkerCNN, float]:
    """(model, probability from which a crop counts as lit)."""
    device = device or pick_device()
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if checkpoint["input_size_px"] != INPUT_SIZE_PX:
        raise ValueError(f"{path} was trained on {checkpoint['input_size_px']} px inputs, not {INPUT_SIZE_PX}")
    model = BlinkerCNN().to(device)
    model.load_state_dict(checkpoint["weights"])
    return model.eval(), checkpoint["threshold"]
