"""Train MVSA-CLIP on a labeled source domain and validate on a target domain."""

import argparse
import os
import random
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset import DATASETS, IndustrialDataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_root", type=Path, default=Path("data"), help="Root of the dataset folders containing meta.json")
    parser.add_argument("--training_data", choices=DATASETS, default="visa")
    parser.add_argument("--testing_data", choices=DATASETS, default="mvtec")
    parser.add_argument("--backbone_path", type=Path, help="Local OpenAI ViT-L-14-336px.pt archive")
    parser.add_argument("--save_path", type=Path, default=Path("outputs/train"))
    parser.add_argument("--epoch", type=int, default=5)
    parser.add_argument("--learning_rate", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=111)
    args = parser.parse_args()
    if args.epoch < 1 or args.learning_rate <= 0:
        parser.error("Epoch count and learning rate must be positive.")

    from model.trainer import Trainer, report

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    trainer = Trainer(args.backbone_path, args.learning_rate)
    source = IndustrialDataset(args.data_root, args.training_data, trainer.transforms, training=True)
    target = IndustrialDataset(args.data_root, args.testing_data, trainer.transforms)
    loader = DataLoader(source, batch_size=1, shuffle=True)
    output = args.save_path / f"{args.training_data}_to_{args.testing_data}_seed{args.seed}"
    output.mkdir(parents=True, exist_ok=True)
    best = -float("inf")
    for epoch in range(1, args.epoch + 1):
        loss = trainer.train_epoch(loader)
        print(f"Epoch {epoch}/{args.epoch}  loss={loss:.4f}")
        metrics = trainer.evaluate(target)
        report(metrics, output / f"epoch_{epoch}.csv")
        pixel_f1 = metrics["Average"]["f1_px"]
        if pixel_f1 > best:
            best = pixel_f1
            trainer.save(output / "best.pth")
            print(f"Saved {output / 'best.pth'} at epoch {epoch}")


if __name__ == "__main__":
    main()
