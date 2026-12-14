"""Deformable attention across intermediate ViT layers."""

import math

import torch
from torch import nn

from .ops.modules import MSDeformAttn


class MSA(nn.Module):
    """Use the deepest patch sequence to query all four feature levels."""

    def __init__(self, width, heads=16, points=4):
        super().__init__()
        self.cross_attn = MSDeformAttn(width, 4, heads, points)
        self.query_norm = nn.LayerNorm(width, eps=1e-6)
        self.feat_norm = nn.LayerNorm(width, eps=1e-6)
        self.norm1 = nn.LayerNorm(width, eps=1e-6)
        self.self_attn = MSDeformAttn(width, 1, heads, points)
        for parameter in self.parameters():
            if parameter.dim() > 1:
                nn.init.xavier_uniform_(parameter)
        for layer in (self.cross_attn, self.self_attn):
            layer._reset_parameters()

    def forward(self, features):
        query = features[-1][:, 1:]
        cls = features[-1][:, :1]
        side = math.isqrt(query.shape[1])
        memory = torch.cat([level[:, 1:] for level in features], dim=1)
        shapes = torch.tensor([(side, side)] * len(features), device=query.device)
        offsets = torch.arange(len(features), device=query.device) * (side * side)

        # Patch centers in normalized image coordinates.
        axis = torch.linspace(0.5, side - 0.5, side, device=query.device)
        y, x = torch.meshgrid(axis, axis, indexing="ij")
        reference = torch.stack([x / side, y / side], dim=-1).reshape(1, -1, 1, 2)
        cross = self.cross_attn(
            self.query_norm(query), reference, self.feat_norm(memory), shapes, offsets
        )
        normalized = self.norm1(cross)
        # Keep tensor-valued divisors for the refinement grid under mixed precision.
        height, width = shapes[0]
        refinement_grid = torch.stack([x / width, y / height], dim=-1).reshape(1, -1, 1, 2)
        refined = self.self_attn(
            normalized, refinement_grid, normalized, shapes[:1], offsets[:1]
        )
        return [torch.cat([cls, sequence], dim=1) for sequence in (cross, refined, query)]
