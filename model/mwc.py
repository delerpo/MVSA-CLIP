import math

import torch
from torch import nn


class MWC(nn.Module):
    """Modulate four channel groups with spatially adaptive convolutional gates."""

    def __init__(self, dim=768):
        super().__init__()
        self.n_levels = 4
        chunk_dim = dim // self.n_levels

        self.LKA1 = nn.Conv2d(chunk_dim, chunk_dim, 3, 1, 1, groups=chunk_dim)
        self.LKA7 = nn.Sequential(
            nn.Conv2d(chunk_dim, chunk_dim, 7, 1, 7 // 2, groups=chunk_dim),
            nn.Conv2d(chunk_dim, chunk_dim, 9, stride=1, padding=(9 // 2) * 4, groups=chunk_dim, dilation=4),
            nn.Conv2d(chunk_dim, chunk_dim, 1, 1, 0))
        self.LKA5 = nn.Sequential(
            nn.Conv2d(chunk_dim, chunk_dim, 5, 1, 5 // 2, groups=chunk_dim),
            nn.Conv2d(chunk_dim, chunk_dim, 7, stride=1, padding=(7 // 2) * 3, groups=chunk_dim, dilation=3),
            nn.Conv2d(chunk_dim, chunk_dim, 1, 1, 0))
        self.LKA3 = nn.Sequential(
            nn.Conv2d(chunk_dim, chunk_dim, 3, 1, 1, groups=chunk_dim),
            nn.Conv2d(chunk_dim, chunk_dim, 5, stride=1, padding=(5 // 2) * 2, groups=chunk_dim, dilation=2),
            nn.Conv2d(chunk_dim, chunk_dim, 1, 1, 0))

        self.LKA = [self.LKA1, self.LKA3, self.LKA5, self.LKA7]

        self.X1 = nn.Conv2d(chunk_dim, chunk_dim, 1, 1, 0, groups=chunk_dim)
        self.X3 = nn.Conv2d(chunk_dim, chunk_dim, 3, 1, 1, groups=chunk_dim)
        self.X5 = nn.Conv2d(chunk_dim, chunk_dim, 5, 1, 5 // 2, groups=chunk_dim)
        self.X7 = nn.Conv2d(chunk_dim, chunk_dim, 7, 1, 7 // 2, groups=chunk_dim)

        self.X = [self.X1, self.X3, self.X5, self.X7]

        self.aggr = nn.Conv2d(dim, dim, 1, 1, 0)

        self.scale = nn.Parameter(torch.zeros((1, dim, 1, 1)), requires_grad=True)
        self._reset_parameters()

    def _reset_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, x):
        B, hw, dim = x.shape
        h = w = int(math.sqrt(hw))
        # Preserve the token layout used to train the released architecture.
        x = x.reshape(B, dim, h, w)
        shortcut = x.clone()
        h, w = x.size()[-2:]

        xc = x.chunk(self.n_levels, dim=1)
        out = []
        for i in range(self.n_levels):
            gate = self.LKA[i](xc[i])
            out.append(self.X[i](xc[i]) * gate)

        out = self.aggr(torch.cat(out, dim=1)) * self.scale + shortcut
        return out.reshape(B, h * w, dim)
