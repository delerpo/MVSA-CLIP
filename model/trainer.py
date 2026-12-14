"""Optimization and evaluation for the MVSA-CLIP adaptation layers."""

import csv
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.ndimage import gaussian_filter
from torch.utils.data import DataLoader
from tqdm import tqdm

from loss import BinaryDiceLoss, FocalLoss
from metrics import calculate_average_metric, calculate_metric
from .clip import image_transforms, load_backbone
from .mvsa_clip import MVSAClip


class Trainer:
    def __init__(self, backbone_path=None, learning_rate=None):
        if not torch.cuda.is_available():
            raise RuntimeError("MVSA-CLIP requires CUDA and the deformable attention operator.")
        self.device = torch.device("cuda")
        self.size = 518
        self.transforms = image_transforms(self.size)
        backbone = load_backbone(self.size, backbone_path).to(self.device)
        self.model = MVSAClip(backbone, self.size).to(self.device)
        self.adapters = {
            name: parameter for name, parameter in self.model.named_parameters()
            if parameter.requires_grad
        }
        if learning_rate is not None:
            self.focal = FocalLoss()
            self.dice = BinaryDiceLoss()
            slow = ("patch_token_layer.", "cls_token_layer.", "fusion.")
            groups = [
                {"params": parameter, "lr": learning_rate * (1e-3 if name.startswith(slow) else 1.0)}
                for name, parameter in self.adapters.items()
            ]
            self.optimizer = torch.optim.AdamW(groups, betas=(0.5, 0.999))

    def save(self, path):
        # Retain the key prefix used by existing adapter checkpoints.
        torch.save({"clip_model." + k: v.detach() for k, v in self.adapters.items()}, path)

    def load(self, path):
        state = torch.load(path, map_location="cpu")
        expected = {"clip_model." + name for name in self.adapters}
        if set(state) != expected:
            raise ValueError(
                f"Incompatible adapter checkpoint. Missing keys: {sorted(expected - set(state))}. "
                f"Unexpected keys: {sorted(set(state) - expected)}."
            )
        # Only the frozen backbone is omitted. PyTorch checks every tensor shape.
        self.model.load_state_dict(
            {key.removeprefix("clip_model."): value for key, value in state.items()}, strict=False
        )

    def train_epoch(self, loader):
        self.model.train()
        self.model.backbone.eval()
        total = 0.0
        progress = tqdm(loader, desc="Training")
        for sample in progress:
            image = sample["img"].to(self.device)
            mask = (sample["img_mask"].to(self.device).squeeze() > 0.5).float()
            target = sample["anomaly"].to(self.device).unsqueeze(1)
            self.optimizer.zero_grad()
            maps, scores = self.model(image, sample["cls_name"][0], aggregation=False)
            classification = self.focal(scores, target)
            segmentation = sum(
                self.focal(am, mask) + self.dice(am[:, 1], mask) + self.dice(am[:, 0], 1 - mask)
                for am in maps
            )
            loss = classification + segmentation
            loss.backward()
            self.optimizer.step()
            total += loss.item()
            progress.set_postfix(loss=f"{loss.item():.4f}")
        return total / len(loader)

    @torch.no_grad()
    def predict(self, image, category):
        self.model.eval()
        heatmap, scores = self.model(image.to(self.device), category)
        return gaussian_filter(heatmap[0].cpu().numpy(), sigma=4), scores[0].item()

    @torch.no_grad()
    def evaluate(self, dataset, output=None):
        results = {key: [] for key in (
            "cls_names", "imgs_masks", "imgs_gts", "anomaly_maps", "anomaly_scores"
        )}
        if output is not None:
            output.mkdir(parents=True, exist_ok=True)
        for index, sample in enumerate(tqdm(DataLoader(dataset, batch_size=1), desc="Evaluation")):
            category = sample["cls_name"][0]
            heatmap, score = self.predict(sample["img"], category)
            results["cls_names"].append(category)
            results["imgs_masks"].append((sample["img_mask"][0, 0].numpy() > 0.5).astype(np.float32))
            results["imgs_gts"].append(sample["anomaly"].item())
            results["anomaly_maps"].append(heatmap)
            results["anomaly_scores"].append(score)
            if output is not None:
                save_overlay(sample["img_path"][0], heatmap, output / f"{category}_{index:05d}.png")
        metrics = {name: calculate_metric(results, name) for name in dataset.classes}
        metrics["Average"] = calculate_average_metric(metrics)
        return metrics


def save_overlay(path, heatmap, destination):
    image = cv2.resize(cv2.imread(str(path)), heatmap.shape[::-1])
    colors = cv2.applyColorMap((heatmap * 255).astype(np.uint8), cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(colors, 0.5, image, 0.5, 0)
    if not cv2.imwrite(str(destination), cv2.hconcat([image, overlay])):
        raise OSError(f"Could not write {destination}")


def report(metrics, destination):
    with Path(destination).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["category", *metrics["Average"]])
        writer.writeheader()
        for name, row in metrics.items():
            writer.writerow({"category": name, **row})
    print("  ".join(f"{name}={value:.2f}" for name, value in metrics["Average"].items()))
