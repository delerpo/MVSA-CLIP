"""Load the OpenAI ViT-L/14@336 backbone and interpolate its spatial grid."""

import hashlib
import json
from pathlib import Path

import torch
from torchvision import transforms

from .backbone import CLIP, build_model_from_openai_state_dict, resize_pos_embed

URL = "https://openaipublic.azureedge.net/clip/models/3035c92b350959924f9f00213499208652fc7ea050643e8b385c2dac08641f02/ViT-L-14-336px.pt"
MEAN = (0.48145466, 0.4578275, 0.40821073)
STD = (0.26862954, 0.26130258, 0.27577711)


def load_backbone(image_size, path=None):
    if path is None:
        path = Path.home() / ".cache" / "clip" / URL.split("/")[-1]
        expected = URL.split("/")[-2]
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.hub.download_url_to_file(URL, str(path), hash_prefix=expected)
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 ** 2), b""):
                digest.update(chunk)
        if digest.hexdigest() != expected:
            raise ValueError(f"Invalid CLIP cache file: {path}")

    config = json.loads(Path(__file__).with_name("ViT-L-14-336.json").read_text())
    config["vision_cfg"]["image_size"] = image_size
    original = torch.jit.load(str(path), map_location="cpu").eval()
    # Reproduce the precision conversion used by the pretrained OpenCLIP loader.
    source = build_model_from_openai_state_dict(original.state_dict(), cast_dtype=None)
    del original
    state = source.float().state_dict()
    model = CLIP(**config)
    resize_pos_embed(state, model)
    model.load_state_dict(state, strict=True)
    return model.eval().requires_grad_(False)


def image_transforms(image_size):
    size = (image_size, image_size)
    image = transforms.Compose([
        transforms.Resize(size, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(size),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    mask = transforms.Compose([
        transforms.Resize(size), transforms.CenterCrop(size), transforms.ToTensor()
    ])
    return image, mask
