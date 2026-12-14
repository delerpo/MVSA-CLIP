"""CCDPL builds paired normal and anomalous class representations."""

import json
from functools import lru_cache
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .clip.tokenizer import SimpleTokenizer


class CCDPL(nn.Module):
    """Combine class descriptions with generic states before text encoding."""

    templates = (
        "a bad photo of a {}.",
        "a low resolution photo of the {}.",
        "a bad photo of the {}.",
        "a cropped photo of the {}.",
    )
    generic = {
        "normal": ('{}', 'flawless {}', 'perfect {}', 'unblemished {}', '{} without flaw', '{} without defect', '{} without damage'),
        "abnormal": ('damaged {}', 'broken {}', '{} with flaw', '{} with defect', '{} with damage'),
    }

    def __init__(self):
        super().__init__()
        self.tokenizer = SimpleTokenizer()
        self.descriptions = json.loads(
            Path(__file__).with_name("descriptions.json").read_text(encoding="utf-8")
        )

    def sentences(self, category, state):
        key = category.replace("_", " ").replace("-", " ")
        if key not in self.descriptions:
            raise ValueError(f"Unknown industrial category: {category}")
        entry = self.descriptions[key]
        details = [f"{state} {{}} with {item}" for item in entry[state].split(",")]
        return [
            template.format(phrase.format(entry["name"]))
            for phrase in details + list(self.generic[state])
            for template in self.templates
        ]

    @lru_cache(maxsize=128)
    def tokens(self, category, state):
        # Only token IDs are fixed. Text embeddings depend on the input image.
        sentences = self.sentences(category, state)
        ids = torch.zeros(len(sentences), 77, dtype=torch.int)
        start = self.tokenizer.encoder["<|startoftext|>"]
        end = self.tokenizer.encoder["<|endoftext|>"]
        for row, sentence in enumerate(sentences):
            sequence = [start, *self.tokenizer.encode(sentence), end]
            if len(sequence) > ids.shape[1]:
                raise ValueError(f"CLIP context length exceeded: {sentence}")
            ids[row, :len(sequence)] = torch.tensor(sequence)
        return ids

    def forward(self, encode_text, category, device):
        prototypes = []
        for state in ("normal", "abnormal"):
            features = encode_text(self.tokens(category, state).to(device))
            features /= features.norm(dim=-1, keepdim=True)
            prototype = features.mean(dim=0)
            prototype /= prototype.norm()
            prototypes.append(prototype)
        return F.normalize(torch.stack(prototypes, dim=1).unsqueeze(0), dim=1)


class HybridPrompt(nn.Module):
    """Inject learned and image-conditioned context into the frozen encoders."""

    def __init__(self, channel, length=5, depth=4):
        super().__init__()
        self.length = length
        self.static_prompts = nn.ParameterList(
            [nn.Parameter(torch.empty(length, channel)) for _ in range(depth)]
        )
        for prompt in self.static_prompts:
            nn.init.normal_(prompt, std=0.02)

    def forward(self, x, index, dynamic, *, text=False):
        # The first text block processes the original sequence.
        if index >= len(self.static_prompts) or (text and index == 0):
            return x
        static = self.static_prompts[index].unsqueeze(0).expand(x.shape[1], -1, -1)
        context = (dynamic + static).permute(1, 0, 2).half()
        if text:
            return torch.cat([x[:1], context, x[1 + self.length:]], dim=0)
        prefix = x if index == 0 else x[:-self.length]
        return torch.cat([prefix, context], dim=0)
