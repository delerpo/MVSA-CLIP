"""Industrial anomaly datasets using the AdaCLIP meta.json layout."""

import json
import random
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from torch.utils.data import Dataset

DATASETS = {
    "mvtec": ("mvtec_anomaly_detection", ('bottle', 'cable', 'capsule', 'carpet', 'grid', 'hazelnut', 'leather', 'metal_nut', 'pill', 'screw', 'tile', 'toothbrush', 'transistor', 'wood', 'zipper')),
    "visa": ("VisA_20220922", ('candle', 'capsules', 'cashew', 'chewinggum', 'fryum', 'macaroni1', 'macaroni2', 'pcb1', 'pcb2', 'pcb3', 'pcb4', 'pipe_fryum')),
    "mpdd": ("MPDD", ('bracket_black', 'bracket_brown', 'bracket_white', 'connector', 'metal_plate', 'tubes')),
    "btad": ("BTech_Dataset_transformed", ('01', '02', '03')),
    "sdd": ("SDD_anomaly_detection", ('SDD',)),
    "dagm": ("DAGM_anomaly_detection", ('Class1', 'Class2', 'Class3', 'Class4', 'Class5', 'Class6', 'Class7', 'Class8', 'Class9', 'Class10')),
    "dtd": ("DTD-Synthetic", ('Blotchy_099', 'Fibrous_183', 'Marbled_078', 'Matted_069', 'Mesh_114', 'Perforated_037', 'Stratified_154', 'Woven_001', 'Woven_068', 'Woven_104', 'Woven_125', 'Woven_127')),
}


class IndustrialDataset(Dataset):
    """Use labeled source images for training and the target domain for evaluation."""

    def __init__(self, root, name, transforms, training=False):
        folder, self.classes = DATASETS[name]
        self.root = Path(root) / folder
        self.transform, self.mask_transform = transforms
        self.augmentation_rate = 0.2 if training and name == "mvtec" else 0.0
        # The labeled split contains both normal and defective samples.
        with (self.root / "meta.json").open(encoding="utf-8") as stream:
            self.groups = json.load(stream)["test"]
        self.samples = [item for category in self.classes for item in self.groups[category]]

    def __len__(self):
        return len(self.samples)

    def _read(self, item):
        path = self.root / item["img_path"]
        if path.suffix.lower() == ".tif":
            image = Image.fromarray(cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB))
        else:
            image = Image.open(path).convert("RGB")
        if item["anomaly"] and item["mask_path"]:
            mask = np.asarray(Image.open(self.root / item["mask_path"]).convert("L")) > 0
            mask = Image.fromarray(mask.astype(np.uint8) * 255)
        else:
            mask = Image.new("L", image.size)
        return image, mask

    def _mosaic(self, category):
        # Four-image augmentation adapted from April-GAN.
        pairs = [self._read(item) for item in random.sample(self.groups[category], 4)]
        width, height = pairs[0][0].size
        image = Image.new("RGB", (2 * width, 2 * height))
        mask = Image.new("L", image.size)
        for index, (tile, annotation) in enumerate(pairs):
            origin = (index % 2 * width, index // 2 * height)
            image.paste(tile, origin)
            mask.paste(annotation, origin)
        return image, mask

    def __getitem__(self, index):
        item = self.samples[index]
        if random.random() < self.augmentation_rate:
            image, mask = self._mosaic(item["cls_name"])
        else:
            image, mask = self._read(item)
        return {
            "img": self.transform(image),
            "img_mask": self.mask_transform(mask),
            "cls_name": item["cls_name"],
            "anomaly": item["anomaly"],
            "img_path": str(self.root / item["img_path"]),
        }
