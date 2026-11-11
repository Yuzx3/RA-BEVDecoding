# SPDX-License-Identifier: MIT
#
# C3) Distance-adaptive focal loss supervision: far (small, hard-to-detect)
# objects get up-weighted relative to near ones, to counteract detection
# difficulty growing with ground distance from a fixed roadside camera.
#
# This reimplements the standard CornerNet/CenterNet-style Gaussian focal
# loss formula used by `GaussianFocalLoss` (this repo does not vendor mmdet's
# loss source, only re-exports a few unrelated losses in
# mmdet3d/models/losses/__init__.py -- see that file), then multiplies the
# elementwise loss by a static per-pixel distance weight before reduction.
# Same call signature as GaussianFocalLoss: `forward(pred, target,
# avg_factor=...)`, so it is a drop-in replacement for `loss_cls` in the
# CenterHead config.

import torch
from torch import nn

from mmdet3d.models.builder import LOSSES

__all__ = ["DistanceAdaptiveFocalLoss"]


@LOSSES.register_module()
class DistanceAdaptiveFocalLoss(nn.Module):
    def __init__(
        self,
        alpha: float = 2.0,
        gamma: float = 4.0,
        gamma_far: float = 1.0,
        reduction: str = "mean",
        pc_range=None,
        voxel_size=None,
        out_size_factor: int = 4,
        loss_weight: float = 1.0,
    ):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.gamma_far = gamma_far
        self.reduction = reduction
        self.pc_range = pc_range
        self.voxel_size = voxel_size
        self.out_size_factor = out_size_factor
        self.loss_weight = loss_weight
        self._distance_weight_cache = None

    def _get_distance_weight(self, H: int, W: int, device) -> torch.Tensor:
        if self._distance_weight_cache is not None and self._distance_weight_cache.shape[-2:] == (H, W):
            return self._distance_weight_cache.to(device)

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
            dist = torch.arange(H, device=device, dtype=torch.float32).view(H, 1).expand(H, W)

        dist = dist / dist.amax().clamp_min(1e-6)
        weight = 1.0 + self.gamma_far * dist
        self._distance_weight_cache = weight.view(1, 1, H, W)
        return self._distance_weight_cache.to(device)

    def forward(self, pred: torch.Tensor, target: torch.Tensor, avg_factor=None):
        eps = 1e-12
        pos_weights = target.eq(1).float()
        neg_weights = (1 - target).pow(self.gamma)
        pos_loss = -(pred + eps).log() * (1 - pred).pow(self.alpha) * pos_weights
        neg_loss = -(1 - pred + eps).log() * pred.pow(self.alpha) * neg_weights
        elementwise_loss = pos_loss + neg_loss  # (B, num_cls, H, W)

        H, W = elementwise_loss.shape[-2:]
        dist_weight = self._get_distance_weight(H, W, pred.device)
        elementwise_loss = elementwise_loss * dist_weight

        total = elementwise_loss.sum()
        if avg_factor is not None:
            loss = total / max(avg_factor, eps)
        elif self.reduction == "mean":
            loss = elementwise_loss.mean()
        elif self.reduction == "sum":
            loss = total
        else:
            loss = elementwise_loss
        return self.loss_weight * loss
