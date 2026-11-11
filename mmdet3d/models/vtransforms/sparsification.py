# SPDX-License-Identifier: MIT
#
# B2 (single-frame part): sparsification of the elastic-granularity voxel
# grid via ray-wise depth-probability accumulation (proposal formula 3) and a
# two-level "activate then occupy" threshold decision.
#
# NOTE (scope): the proposal's B2 also specifies a recursive-Bayesian
# temporal update (formula 4) across consecutive frames. That part needs a
# persistent per-camera occupancy state and sequential (non-shuffled) frame
# access, which the current single-frame training pipeline (num_sweeps=1,
# shuffled batches) does not provide -- see docs/B2_B3_C3_design.md for the
# discussion. This file implements only the single-frame spatial
# sparsification (formula 3 + dual threshold); the temporal part is left for
# later once the data pipeline question is settled.

from typing import Tuple

import torch
from torch import nn

__all__ = ["VoxelOccupancyAccumulator", "DualThresholdGate", "SparsificationMixin"]


class VoxelOccupancyAccumulator:
    """Implements formula (3): accumulate depth-probability mass along each
    ray into the BEV/voxel grid to get P_occ(v), restricted to a window
    around each ray's peak (the "仅对射线末端附近的体素...执行高概率累积计算"
    optimization in the proposal, to avoid wasting compute on low-probability
    bins).

    Design note: this does NOT need the raw softmax `depth` tensor from
    get_cam_feats. Every LSS-style get_cam_feats in this codebase builds the
    frustum feature as `x[..., d, ...] = depth[..., d, ...] * raw_feat[...]`,
    where `raw_feat` does not depend on d (it is a single per-pixel feature
    vector, broadcast across all D bins before the multiply). That means the
    per-bin L2 norm ``||x[..., d, ...]||`` is *exactly* proportional to
    ``depth[..., d, ...]`` (the constant ``||raw_feat||`` factor cancels out
    once you normalize across d) -- so the depth distribution can be
    recovered exactly from `x` alone, with no approximation error. This lets
    `SparsificationMixin` work purely by overriding `bev_pool` (which already
    receives `x`), without touching or duplicating any existing
    `get_cam_feats` implementation.
    """

    def __init__(self, window_bins: int = 6):
        self.window_bins = window_bins

    def compute_depth_prob(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, N, D, H, W, C) frustum feature volume. Returns (B, N, D, H, W)
        depth probability, recovered from x (see class docstring)."""
        energy = x.norm(dim=-1)
        depth_prob = energy / energy.sum(dim=2, keepdim=True).clamp_min(1e-8)
        return depth_prob

    def restrict_to_peak_window(self, depth_prob: torch.Tensor) -> torch.Tensor:
        """Zero out probability mass more than `window_bins` away from each
        ray's peak (argmax) bin."""
        B, N, D, H, W = depth_prob.shape
        argmax = depth_prob.argmax(dim=2, keepdim=True)  # (B, N, 1, H, W)
        d_idx = torch.arange(D, device=depth_prob.device).view(1, 1, D, 1, 1)
        window_mask = (d_idx - argmax).abs() <= self.window_bins
        return depth_prob * window_mask


class DualThresholdGate(nn.Module):
    """Two-level "activate then occupy" decision (T_active, T_occ), with a
    straight-through estimator (STE) so the hard threshold stays trainable:
    forward pass uses the hard 0/1 decision, backward pass flows the gradient
    of a sigmoid relaxation. A cell only counts as occupied if it passes
    *both* the (looser) active threshold and the (stricter) occupied
    threshold -- matching "低阈值激活-高阈值占用" in the proposal.
    """

    def __init__(self, t_active: float = 0.1, t_occ: float = 0.7, sharpness: float = 50.0):
        super().__init__()
        self.t_active = t_active
        self.t_occ = t_occ
        self.sharpness = sharpness

    def _ste_threshold(self, p: torch.Tensor, t: float) -> torch.Tensor:
        hard = (p >= t).float()
        soft = torch.sigmoid((p - t) * self.sharpness)
        return hard + soft - soft.detach()

    def forward(self, p_occ: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        active = self._ste_threshold(p_occ, self.t_active)
        occupied = self._ste_threshold(p_occ, self.t_occ)
        mask = active * occupied
        return mask, active, occupied


class SparsificationMixin:
    """B2 (single-frame): masks the pooled BEV feature by the dual-threshold
    occupancy decision above.

    Overrides only `bev_pool` (and `__init__`, to set up its two submodules),
    exactly like `BilinearBEVSplatMixin` (B3) -- so it composes with either
    the baseline hard-floor pooling or B3's bilinear splat via normal
    multiple inheritance / MRO, and does not touch any existing class:
      - `LSSV2XAdaptiveSparseTransform(SparsificationMixin, LSSV2XAdaptiveTransform)`
        -> B1 + B2
      - `LSSV2XAdaptiveSparseFillTransform(SparsificationMixin, BilinearBEVSplatMixin, LSSV2XAdaptiveTransform)`
        -> B1 + B2 + B3 (`self.bev_pool`'s `super().bev_pool(...)` call chains
        into `BilinearBEVSplatMixin.bev_pool`, so both mechanisms apply)

    Note on cost: this calls the (inherited) real `bev_pool` implementation
    twice per forward -- once for the actual C-channel feature, once
    (cheaply, C=1) for the occupancy probability -- rather than a single
    fused pass. Simpler and safer to reason about for a first version; if
    profiling shows this matters, the two can be fused into one pooling call
    with C+1 channels.
    """

    def __init__(self, *args, sparsify_cfg: dict = None, **kwargs):
        super().__init__(*args, **kwargs)
        cfg = sparsify_cfg or {}
        self.occupancy_accumulator = VoxelOccupancyAccumulator(
            window_bins=cfg.get("window_bins", 6)
        )
        self.dual_threshold_gate = DualThresholdGate(
            t_active=cfg.get("t_active", 0.1),
            t_occ=cfg.get("t_occ", 0.7),
            sharpness=cfg.get("sharpness", 50.0),
        )

    def bev_pool(self, geom_feats, x):
        depth_prob = self.occupancy_accumulator.compute_depth_prob(x)
        depth_prob = self.occupancy_accumulator.restrict_to_peak_window(depth_prob)

        pooled_feat = super().bev_pool(geom_feats, x)  # (B, C*Z, X, Y)
        pooled_prob = super().bev_pool(geom_feats, depth_prob.unsqueeze(-1))  # (B, 1*Z, X, Y)

        mask, active, occupied = self.dual_threshold_gate(pooled_prob)
        mask_expanded = mask.repeat_interleave(self.C, dim=1)  # -> (B, C*Z, X, Y)

        # kept for inspection / potential aux losses or logging, not used by
        # the forward computation itself
        self._last_sparsification_stats = {
            "p_occ": pooled_prob,
            "active": active,
            "occupied": occupied,
            "mask": mask,
        }
        return pooled_feat * mask_expanded
