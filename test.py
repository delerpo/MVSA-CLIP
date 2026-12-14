"""Evaluate an MVSA-CLIP checkpoint on a dataset or a single image."""

import argparse
from pathlib import Path

from PIL import Image

from dataset import DATASETS, IndustrialDataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckt_path", type=Path, required=True, help="Trained MVSA-CLIP adapter checkpoint")
    parser.add_argument("--backbone_path", type=Path, help="Local OpenAI ViT-L-14-336px.pt archive")
    parser.add_argument("--data_root", type=Path, default=Path("data"))
    parser.add_argument("--testing_data", choices=DATASETS, default="mvtec")
    parser.add_argument("--testing_model", choices=("dataset", "image"), default="dataset")
    parser.add_argument("--image_path", type=Path)
    parser.add_argument("--class_name", help="Industrial category for single-image inference")
    parser.add_argument("--save_path", type=Path, default=Path("outputs/test"))
    parser.add_argument("--save_fig", action="store_true", help="Save dataset localization overlays")
    args = parser.parse_args()
    if not args.ckt_path.is_file():
        parser.error(f"Checkpoint not found: {args.ckt_path}")
    if args.testing_model == "image" and not (
        args.image_path and args.image_path.is_file() and args.class_name
    ):
        parser.error("Single-image inference requires --image_path and --class_name.")

    from model.trainer import Trainer, report, save_overlay

    trainer = Trainer(args.backbone_path)
    trainer.load(args.ckt_path)
    args.save_path.mkdir(parents=True, exist_ok=True)
    if args.testing_model == "image":
        with Image.open(args.image_path) as source:
            image = trainer.transforms[0](source.convert("RGB")).unsqueeze(0)
        heatmap, score = trainer.predict(image, args.class_name)
        destination = args.save_path / f"{args.image_path.stem}_prediction.png"
        save_overlay(args.image_path, heatmap, destination)
        print(f"Anomaly score={score:.6f}  output={destination}")
    else:
        dataset = IndustrialDataset(args.data_root, args.testing_data, trainer.transforms)
        figures = args.save_path / args.testing_data if args.save_fig else None
        report(trainer.evaluate(dataset, figures), args.save_path / f"{args.testing_data}.csv")


if __name__ == "__main__":
    main()
