# SPDX-License-Identifier: MIT
#
# C3) Instance Context Relation Aggregation (ICRA), proposal formulas 14-16:
#
#   Q      = f_sel(B_F')            in R^(K x C)   -- top-K salient instances
#   Q~     = f_agg(Q, B_F')         in R^(K x C)    -- each instance
#            cross-attends to the full scene feature to gather its
#            surrounding multimodal context
#   B_F^   = f_I2S(B_F', Q~)        in R^(W x H x C) -- enhanced instance
#            features are written back into the scene feature
#
# `ICRACenterHead` is a thin subclass of the existing `CenterHead` (from
# mmdet3d/models/heads/bbox/centerpoint.py, untouched) that only overrides
# `forward_single` to run the scene feature through `ICRAModule` before the
# existing `shared_conv` + `task_heads`. Nothing else about CenterHead
# changes -- `loss`, `get_bboxes`, `get_targets`, etc. are all inherited as-is.

import torch
from torch import nn

from mmdet3d.models.builder import HEADS

from .centerpoint import CenterHead

__all__ = ["ICRAModule", "ICRACenterHead"]


class ICRAModule(nn.Module):
    """f_sel + f_agg + f_I2S (formulas 14-16).

    f_sel: top-K instance query selection via a lightweight auxiliary
        saliency head (1x1 conv -> per-cell score, top-K by score).
    f_agg: the K instance queries cross-attend to the full BEV scene feature
        (standard multi-head attention) to aggregate their surrounding
        multimodal context.
    f_I2S: the enhanced instance queries are scattered back to their
        original spatial locations (residual), producing an enhanced scene
        feature of the same shape as the input.
    """

    def __init__(self, channels: int, num_instances: int = 100, num_heads: int = 4):
        super().__init__()
        self.num_instances = num_instances
        self.saliency_head = nn.Conv2d(channels, 1, 1)
        self.attn = nn.MultiheadAttention(channels, num_heads, batch_first=True)
        self.merge = nn.Sequential(
            nn.Linear(channels, channels),
            nn.ReLU(True),
            nn.Linear(channels, channels),
        )
        # Zero-init the final projection so ICRA starts as an identity
        # pass-through: merge(Q_agg) ~= 0 at step 0, so Q_enhanced = Q +
        # merge(Q_agg) ~= Q (the exact original token value), and scattering
        # it back is a no-op. Without this, the randomly-initialized merge
        # layer injects a full-strength random perturbation into the top-K
        # *most object-like* BEV cells from iteration 1 -- exactly the cells
        # where precise orientation regression matters most, which is what
        # was driving the aos/3D-AP regression on elongated, orientation-
        # sensitive classes (Cyclist) observed in the B1+B3+C3 ablation.
        nn.init.zeros_(self.merge[-1].weight)
        nn.init.zeros_(self.merge[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        k = min(self.num_instances, H * W)

        saliency = self.saliency_head(x).flatten(2).squeeze(1)  # (B, H*W)
        _, topk_idx = saliency.topk(k, dim=1)  # (B, K)

        scene_tokens = x.flatten(2).permute(0, 2, 1)  # (B, H*W, C) -- B_F'
        idx_expand = topk_idx.unsqueeze(-1).expand(-1, -1, C)  # (B, K, C)

        Q = torch.gather(scene_tokens, 1, idx_expand)  # f_sel -> (B, K, C)
        Q_agg, _ = self.attn(
    Q,
    scene_tokens,
    scene_tokens,
    need_weights=False,
)
        Q_enhanced = Q + self.merge(Q_agg)

        out_tokens = scene_tokens.scatter(1, idx_expand, Q_enhanced)  # f_I2S
        return out_tokens.permute(0, 2, 1).view(B, C, H, W)  # B_F^


@HEADS.register_module()
class ICRACenterHead(CenterHead):
    """CenterHead with an ICRAModule applied to the input scene feature
    before the existing shared_conv + per-task heads. Accepts one extra
    constructor arg, `icra_cfg` (num_instances, num_heads -- see
    ICRAModule); everything else is passed straight through to CenterHead
    unchanged."""

    def __init__(self, *args, icra_cfg: dict = None, **kwargs):
        super().__init__(*args, **kwargs)
        icra_cfg = icra_cfg or {}
        self.icra = ICRAModule(
            channels=self.in_channels,
            num_instances=icra_cfg.get("num_instances", 100),
            num_heads=icra_cfg.get("num_heads", 4),
        )

    def forward_single(self, x):
        x = self.icra(x)
        return super().forward_single(x)
