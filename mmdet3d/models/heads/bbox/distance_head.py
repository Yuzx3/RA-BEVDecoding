# SPDX-License-Identifier: MIT
#
# C3) Distance-decoupled detection head: the roadside "near-dense far-sparse"
# sampling bias means the same object looks different (scale, feature
# statistics) depending on its ground distance from the camera. Rather than
# building a fully separate set of conv towers per distance band (a bigger
# architecture change), this applies a distance-conditioned FiLM (Feature-wise
# Linear Modulation) to the input feature before the existing SeparateHead
# conv towers, so the same shared weights can adapt their behavior based on
# where in the BEV grid (i.e. how far from the camera) each cell is.
#
# Registered as a new HEADS type, `DistanceDecoupledSeparateHead`, a subclass
# of the existing `SeparateHead` (untouched) -- selected via
# `separate_head.type` in the CenterHead config, exactly like the baseline
# `SeparateHead`.

import torch
from torch import nn

from mmdet3d.models.builder import HEADS

from .centerpoint import SeparateHead

__all__ = ["DistanceDecoupledSeparateHead"]


@HEADS.register_module()
class DistanceDecoupledSeparateHead(SeparateHead):
    def __init__(
        self,
        in_channels,
        heads,
        pc_range=None,
        voxel_size=None,
        out_size_factor: int = 4,
        **kwargs,
    ):
        super().__init__(in_channels, heads, **kwargs)
        self.pc_range = pc_range
        self.voxel_size = voxel_size
        self.out_size_factor = out_size_factor
        self.film = nn.Sequential(
            nn.Conv2d(1, max(in_channels // 4, 8), 1),
            nn.ReLU(True),
            nn.Conv2d(max(in_channels // 4, 8), in_channels * 2, 1),
        )
        # Zero-init the final conv so FiLM starts as identity: gamma, beta =
        # film(dist_map).chunk(2) are both exactly 0 at step 0, giving
        # x * (1 + 0) + 0 == x, i.e. DistanceDecoupledSeparateHead behaves
        # exactly like the baseline SeparateHead at initialization. Training
        # then gradually learns a distance-conditioned modulation only where
        # it actually reduces loss, instead of applying a random per-cell
        # affine transform to every task branch (reg/height/dim/rot/vel/
        # heatmap alike) from iteration 1.
        nn.init.zeros_(self.film[-1].weight)
        nn.init.zeros_(self.film[-1].bias)
        self._distance_map_cache = None

    def _get_distance_map(self, H: int, W: int, device) -> torch.Tensor:
        if self._distance_map_cache is not None and self._distance_map_cache.shape[-2:] == (H, W):
            return self._distance_map_cache.to(device)

        if self.pc_range is not None and self.voxel_size is not None:
            xs = (
                (torch.arange(W, device=device, dtype=torch.float32) + 0.5)
                * self.voxel_size[0] * self.out_size_factor + self.pc_range[0]
            )
            ys = (
                (torch.arange(H, device=device, dtype=torch.float32) + 0.5)
                * self.voxel_size[1] * self.out_size_factor + self.pc_range[1]
            )
            yy, xx = torch.meshgrid(ys, xs, indexing="ij")
            dist = torch.sqrt(xx ** 2 + yy ** 2)
        else:
            # fallback proxy if no grid geometry was configured: normalized
            # row index (roadside cameras look down the range axis, so row
            # position is still a reasonable monotonic proxy for distance)
            dist = torch.arange(H, device=device, dtype=torch.float32).view(H, 1).expand(H, W)

        dist = dist / dist.amax().clamp_min(1e-6)
        self._distance_map_cache = dist.view(1, 1, H, W)
        return self._distance_map_cache.to(device)

    def forward(self, x):
        B, C, H, W = x.shape
        dist_map = self._get_distance_map(H, W, x.device).expand(B, 1, H, W)
        gamma, beta = self.film(dist_map).chunk(2, dim=1)
        x = x * (1 + gamma) + beta
        return super().forward(x)
