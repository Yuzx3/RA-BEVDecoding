# SPDX-License-Identifier: MIT
#
# C) MGFF: multi-granularity feature fusion (proposal formula 13).
#
#   B_F = f_MGFF(F_I, B_P) = f_G2R(f_P2G(F_I), B_P)

from typing import List, Sequence

import torch
from torch import nn
from torch.nn import functional as F

from mmdet3d.models.builder import FUSERS

__all__ = ["PointToGridFusion", "GridToRegionFusion", "MGFFFuser"]


class PointToGridFusion(nn.Module):
    def __init__(self, cam_channels: int, lidar_channels: int, out_channels: int, window: int = 3):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Conv2d(cam_channels + lidar_channels, out_channels, 1),
            nn.Sigmoid(),
        )
        self.proj_cam = nn.Conv2d(cam_channels, out_channels, 1, bias=False)
        self.proj_lidar = nn.Conv2d(lidar_channels, out_channels, 1, bias=False)
        self.local = nn.Sequential(
            nn.Conv2d(
                out_channels, out_channels, window, padding=window // 2,
                groups=out_channels, bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(True),
        )

    def forward(self, cam_feat: torch.Tensor, lidar_feat: torch.Tensor) -> torch.Tensor:
        gate = self.gate(torch.cat([cam_feat, lidar_feat], dim=1))
        fused = gate * self.proj_cam(cam_feat) + (1 - gate) * self.proj_lidar(lidar_feat)
        return self.local(fused)


class GridToRegionFusion(nn.Module):
    def __init__(self, channels: int, dilations: Sequence[int] = (1, 2, 4)):
        super().__init__()
        self.branches = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(channels, channels, 3, padding=d, dilation=d, bias=False),
                    nn.BatchNorm2d(channels),
                    nn.ReLU(True),
                )
                for d in dilations
            ]
        )
        self.merge = nn.Sequential(
            nn.Conv2d(channels * len(dilations), channels, 1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = [branch(x) for branch in self.branches]
        return self.merge(torch.cat(feats, dim=1)) + x


@FUSERS.register_module()
class MGFFFuser(nn.Module):
    def __init__(self, in_channels: List[int], out_channels: int, dilations: Sequence[int] = (1, 2, 4)):
        super().__init__()
        assert len(in_channels) == 2, "MGFFFuser expects exactly [camera_channels, lidar_channels]"
        self.in_channels = in_channels
        self.out_channels = out_channels
        cam_c, lidar_c = in_channels
        self.p2g = PointToGridFusion(cam_c, lidar_c, out_channels)
        self.g2r = GridToRegionFusion(out_channels, dilations=dilations)

    def forward(self, inputs: List[torch.Tensor]) -> torch.Tensor:
        cam_feat, lidar_feat = inputs
        if cam_feat.shape[-2:] != lidar_feat.shape[-2:]:
            cam_feat = F.interpolate(
                cam_feat,
                size=lidar_feat.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
        fused = self.p2g(cam_feat, lidar_feat)
        return self.g2r(fused)
