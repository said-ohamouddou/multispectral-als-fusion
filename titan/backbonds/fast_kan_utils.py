# Copyright 2024 Li, Ziyao
# SPDX-License-Identifier: Apache-2.0
# Adapted from https://github.com/ZiyaoLi/fast-kan/blob/master/fastkan/fastkan.py.
# Modified for the benchmark: split helpers, fixed RBF buffers, validation and sensor-specific normalization.
# See ../../third_party/Apache-2.0.txt.

import torch
import torch.nn as nn

class SplineLinear(nn.Linear):
    def __init__(self, in_features: int, out_features: int, init_scale: float = 0.1, **kw) -> None:
        self.init_scale = init_scale
        super().__init__(in_features, out_features, bias=False, **kw)

    def reset_parameters(self) -> None:
        nn.init.trunc_normal_(self.weight, mean=0, std=self.init_scale)

class RadialBasisFunction(nn.Module):
    def __init__(
            self,
            grid_min: float = -2.,
            grid_max: float = 2.,
            num_grids: int = 8,
            denominator: float = None,  # larger denominators lead to smoother basis
    ):
        super().__init__()
        if num_grids < 2 or grid_max <= grid_min:
            raise ValueError('RBF requires at least two grids and grid_max > grid_min')
        self.register_buffer('grid', torch.linspace(grid_min, grid_max, num_grids))
        self.denominator = (grid_max - grid_min) / (num_grids - 1) if denominator is None else denominator
        if self.denominator <= 0:
            raise ValueError('RBF denominator must be positive')

    def forward(self, x):
        return torch.exp(-((x[..., None] - self.grid) / self.denominator) ** 2)
