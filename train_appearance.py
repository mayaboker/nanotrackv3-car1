"""Train the small Car1 appearance encoder on other UAV123 vehicle clips."""
import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from appearance import INPUT_SIZE, crop_vehicle


def training_crops(root, rng):
    vehicles, background = [], []
    for folder in sorted((root / "data_seq/UAV123_10fps").glob("car*")):
        labels = root / "anno/UAV123_10fps" / f"{folder.name}.txt"
        if folder.name == "car1" or not folder.name[3:].isdecimal() or not labels.is_file():
            continue
        boxes = np.loadtxt(labels, delimiter=",")
        valid = np.flatnonzero(np.isfinite(boxes).all(axis=1) & (boxes[:, 2:] >= 12).all(axis=1))
        crops = []
        for index in rng.choice(valid, min(150, len(valid)), replace=False):
            frame = cv2.imread(str(folder / f"{index + 1:06d}.jpg"))
            if frame is None:
                continue
            box = boxes[index].copy()
            box[:2] -= 1
            crops.append(crop_vehicle(frame, box))
            offset = box.copy()
            offset[0] += rng.choice([-1, 1]) * box[2] * 1.5
            patch = crop_vehicle(frame, offset)
            if patch is not None:
                background.append(patch)
        crops = [crop for crop in crops if crop is not None]
        if len(crops) >= 2:
            vehicles.append(np.stack(crops))
    return vehicles, np.stack(background)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--output", type=Path, default=Path("models/vehicle_appearance.onnx"))
    args = parser.parse_args()
    torch.manual_seed(12)
    torch.set_num_threads(1)
    rng = np.random.default_rng(12)
    vehicles, background = training_crops(args.dataset, rng)
    print(f"Training with {len(vehicles)} vehicle clips and {len(background)} background crops", flush=True)
    model = nn.Sequential(
        nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 24, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(24, 32, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d((2, 2)),
        nn.Flatten(), nn.Linear(128, 32),
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    for step in range(450):
        triplets = []
        for identity in rng.integers(len(vehicles), size=24):
            a, p = rng.choice(len(vehicles[identity]), 2, replace=False)
            other = (identity + rng.integers(1, len(vehicles))) % len(vehicles)
            negatives = background if rng.random() < 0.5 else vehicles[other]
            triplets.append((vehicles[identity][a], vehicles[identity][p], negatives[rng.integers(len(negatives))]))
        batch = torch.from_numpy(np.asarray(triplets).reshape(-1, 3, INPUT_SIZE, INPUT_SIZE))
        embeddings = F.normalize(model(batch)).reshape(-1, 3, 32)
        a, p, n = embeddings.unbind(dim=1)
        loss = F.relu(0.25 + (a * n).sum(dim=1) - (a * p).sum(dim=1)).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if (step + 1) % 150 == 0:
            print(f"Step {step + 1}: triplet loss {loss.item():.3f}", flush=True)
    torch.onnx.export(model.eval(), torch.zeros(1, 3, INPUT_SIZE, INPUT_SIZE), str(args.output),
                      input_names=["crop"], output_names=["embedding"], opset_version=13)


if __name__ == "__main__":
    main()
