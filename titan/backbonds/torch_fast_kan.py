# Copyright 2024 Li, Ziyao
# SPDX-License-Identifier: Apache-2.0
# Adapted from https://github.com/ZiyaoLi/fast-kan/blob/master/fastkan/fastkan.py.
# Modified for the benchmark: split helpers, fixed RBF buffers, validation and sensor-specific normalization.
# See ../../third_party/Apache-2.0.txt.

import torch.nn as nn

from .fast_kan_utils import RadialBasisFunction, SplineLinear


class FastKANLayer(nn.Module):
    def __init__(
            self,
            input_dim: int,
            output_dim: int,
            grid_min: float = -2.,
            grid_max: float = 2.,
            num_grids: int = 8,
            use_base_update: bool = True,
            base_activation=nn.SiLU,
            spline_weight_init_scale: float = 0.1,
            use_layernorm: bool = True,
    ) -> None:
        super().__init__()
        # LayerNorm over a single input channel always returns 0 (its bias), which would
        # make the spline branch input-independent; scalar inputs (Optech Titan: one
        # attribute per channel, already standardized) therefore skip it.
        self.layernorm = nn.LayerNorm(input_dim) if use_layernorm else nn.Identity()
        self.rbf = RadialBasisFunction(grid_min, grid_max, num_grids)
        self.spline_linear = SplineLinear(input_dim * num_grids, output_dim, spline_weight_init_scale)
        self.use_base_update = use_base_update
        if use_base_update:
            self.base_activation = base_activation()
            self.base_linear = nn.Linear(input_dim, output_dim)

    def forward(self, x, time_benchmark=False):
        if not time_benchmark:
            spline_basis = self.rbf(self.layernorm(x))
        else:
            spline_basis = self.rbf(x)
        ret = self.spline_linear(spline_basis.view(*spline_basis.shape[:-2], -1))
        if self.use_base_update:
            base = self.base_linear(self.base_activation(x))
            ret = ret + base
        return ret

