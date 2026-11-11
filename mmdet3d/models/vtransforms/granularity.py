# SPDX-License-Identifier: MIT
#
# B1) Scene-content-adaptive variable-granularity voxel grid representation.
#
# This module implements the "B1" innovation described in the technical proposal:
#   1) A joint information-density map H_joint = alpha * H_texture + beta * H_semantic
#      (formulas (1)(2) in the proposal), used to drive a content-adaptive,
#      non-uniform resampling of the image plane (denser where H_joint is high).
#   2) A depth-direction adaptive step size, using a "depth significance" score
#      derived from the depth probability distribution already produced by the
#      LSS depth-net. NOTE: the proposal specifies this should come from
#      "research content A" (an explicit depth-discontinuity/saliency estimator),
#      which was not provided. As agreed, we approximate it here with the
#      entropy of the (coarse) predicted depth distribution: a peaked
#      distribution is treated as a confident/likely depth-discontinuity
#      location (high significance -> finer local step), a flat distribution as
#      a low-significance, texture-less region (low significance -> coarser
#      step). This is a placeholder proxy and should be swapped for the real
#      estimator from research content A once available.
#
# Both mechanisms are implemented so that they only change *where* the frustum
# samples the image/feature plane and *how* the depth bins are spaced; they do
# not change tensor shapes, so they are a drop-in replacement for the fixed,
# scene-independent DID sampling used by the baseline LSSV2XTransform.

from typing import Optional, Tuple

import torch
from torch import nn
from torch.nn import functional as F

__all__ = [
    "JointInformationDensity",
    "DepthSignificance",
    "build_separable_warp_grid",
    "AdaptiveGranularityModule",
]


def _minmax_norm(x: torch.Tensor, dim, eps: float = 1e-6) -> torch.Tensor:
    x_min = x.amin(dim=dim, keepdim=True)
    x_max = x.amax(dim=dim, keepdim=True)
    return (x - x_min) / (x_max - x_min + eps)


class JointInformationDensity(nn.Module):
    """Computes the joint information entropy map H_joint = alpha*H_texture + beta*H_semantic.

    - H_texture: local (windowed) Shannon entropy of a soft histogram built from
      Sobel gradient magnitude. This is a differentiable proxy for "edge
      density / textural complexity" described in the proposal.
    - H_semantic: per-pixel entropy of a lightweight learned class-probability
      head (-sum_c p_c log p_c). The proposal references Mask2Former; since we
      do not have an external semantic segmentation network wired into this
      repo, we implement it as a small conv head trained jointly with the
      detector (an auxiliary semantic branch). Swap `seg_head` for a frozen
      Mask2Former if/when one is available.
    """

    def __init__(
        self,
        in_channels: int,
        num_semantic_classes: int = 11,
        texture_bins: int = 8,
        texture_window: int = 5,
        init_alpha: float = 0.5,
        init_beta: float = 0.5,
    ) -> None:
        super().__init__()
        self.num_semantic_classes = num_semantic_classes
        self.texture_bins = texture_bins
        self.texture_window = texture_window

        # lightweight auxiliary semantic head (per-pixel class logits)
        self.seg_head = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // 2, 3, padding=1, bias=False),
            nn.BatchNorm2d(in_channels // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // 2, num_semantic_classes, 1),
        )

        # Sobel kernels (fixed, non-trainable)
        kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]])
        ky = kx.t()
        self.register_buffer("sobel_kx", kx.view(1, 1, 3, 3))
        self.register_buffer("sobel_ky", ky.view(1, 1, 3, 3))

        # soft-histogram bin centers for texture entropy, fixed over [0, 1]
        centers = torch.linspace(0.0, 1.0, texture_bins)
        self.register_buffer("bin_centers", centers.view(1, texture_bins, 1, 1))

        # learnable fusion weights alpha, beta (kept positive via softplus)
        self.raw_alpha = nn.Parameter(torch.tensor(float(init_alpha)))
        self.raw_beta = nn.Parameter(torch.tensor(float(init_beta)))

    @property
    def alpha(self) -> torch.Tensor:
        return F.softplus(self.raw_alpha)

    @property
    def beta(self) -> torch.Tensor:
        return F.softplus(self.raw_beta)

    def texture_entropy(self, gray: torch.Tensor) -> torch.Tensor:
        """gray: (BN, 1, H, W) in [0, 1]. Returns (BN, 1, H, W) normalized entropy."""
        gx = F.conv2d(gray, self.sobel_kx, padding=1)
        gy = F.conv2d(gray, self.sobel_ky, padding=1)
        grad_mag = torch.sqrt(gx ** 2 + gy ** 2 + 1e-8)
        grad_mag = _minmax_norm(grad_mag, dim=(-2, -1))

        # local windowed soft histogram: soft-assign each pixel's gradient
        # magnitude to `texture_bins` bins (Gaussian kernel over bin centers),
        # then average-pool within a local window to get a local histogram,
        # then compute Shannon entropy of that local histogram.
        sigma = 1.0 / (2 * self.texture_bins)
        diff = grad_mag - self.bin_centers  # (BN, bins, H, W)
        soft_hist = torch.exp(-0.5 * (diff / sigma) ** 2)

        pad = self.texture_window // 2
        local_hist = F.avg_pool2d(
            soft_hist, kernel_size=self.texture_window, stride=1, padding=pad
        )
        local_hist = local_hist / (local_hist.sum(dim=1, keepdim=True) + 1e-8)
        entropy = -(local_hist * torch.log(local_hist + 1e-8)).sum(dim=1, keepdim=True)
        entropy = entropy / torch.log(torch.tensor(float(self.texture_bins)))
        return entropy.clamp(0.0, 1.0)

    def semantic_entropy(self, feat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        logits = self.seg_head(feat)
        probs = logits.softmax(dim=1)
        entropy = -(probs * torch.log(probs + 1e-8)).sum(dim=1, keepdim=True)
        entropy = entropy / torch.log(torch.tensor(float(self.num_semantic_classes)))
        return entropy.clamp(0.0, 1.0), logits

    def forward(self, feat: torch.Tensor) -> dict:
        """feat: (BN, C, H, W) camera feature map (post backbone+neck)."""
        gray = feat.mean(dim=1, keepdim=True)
        gray = _minmax_norm(gray, dim=(-2, -1))

        h_texture = self.texture_entropy(gray)
        h_semantic, seg_logits = self.semantic_entropy(feat)
        h_joint = self.alpha * h_texture + self.beta * h_semantic
        h_joint = h_joint / (self.alpha + self.beta + 1e-8)

        return {
            "h_texture": h_texture,
            "h_semantic": h_semantic,
            "h_joint": h_joint,
            "seg_logits": seg_logits,
        }


class DepthSignificance(nn.Module):
    """Estimates per-pixel depth "significance" (proxy for depth discontinuity /
    saliency from research content A) from a coarse depth probability volume.

    significance = 1 - normalized_entropy(depth_prob along D)
    i.e. a confident/peaked depth distribution => high significance (treated as
    a likely depth boundary / object edge, warranting a finer local step), a
    flat/uncertain distribution => low significance (coarser step is fine).
    """

    def __init__(self, in_channels: int, num_coarse_bins: int = 16) -> None:
        super().__init__()
        self.num_coarse_bins = num_coarse_bins
        # cheap, separate coarse depth prior head (not the main depth-net),
        # used only to derive a significance map for granularity control.
        self.coarse_depth_head = nn.Conv2d(in_channels, num_coarse_bins, 1)

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        logits = self.coarse_depth_head(feat)
        probs = logits.softmax(dim=1)
        entropy = -(probs * torch.log(probs + 1e-8)).sum(dim=1, keepdim=True)
        entropy = entropy / torch.log(torch.tensor(float(self.num_coarse_bins)))
        significance = (1.0 - entropy).clamp(0.0, 1.0)
        return significance


def _inverse_cdf_sample(cdf: torch.Tensor, num_out: int) -> torch.Tensor:
    """cdf: (BN, N) monotonically increasing in [0, 1] (last value == 1).
    Returns (BN, num_out) fractional indices into the original [0, N-1] axis
    such that output samples are placed at equal steps of cumulative density
    (i.e. denser where the source density was higher).
    """
    bn, n = cdf.shape
    device = cdf.device
    targets = torch.linspace(0.0, 1.0, num_out, device=device).view(1, num_out)
    targets = targets.expand(bn, num_out)

    idx = torch.searchsorted(cdf, targets, right=True).clamp(1, n - 1)
    cdf_lo = torch.gather(cdf, 1, idx - 1)
    cdf_hi = torch.gather(cdf, 1, idx)
    denom = (cdf_hi - cdf_lo).clamp_min(1e-8)
    frac = (targets - cdf_lo) / denom
    out_idx = (idx - 1).float() + frac
    out_idx = out_idx.clamp(0.0, float(n - 1))
    return out_idx


def build_separable_warp_grid(
    density_map: torch.Tensor, out_h: int, out_w: int, strength: float = 1.0
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Builds a content-adaptive (separable) resampling grid from a density map.

    density_map: (BN, 1, H, W) non-negative "importance" map (e.g. H_joint).
    strength: 0 => uniform grid (no warp), 1 => fully density-driven warp.
    Returns grid_x, grid_y of shape (BN, out_h, out_w) giving, for every output
    grid location, the corresponding pixel coordinate to sample in the
    *original* density_map resolution (values in [0, W-1] / [0, H-1]).
    """
    bn, _, h, w = density_map.shape
    density = density_map.clamp_min(1e-6)

    # column density (drives the x-warp): average over rows
    col_density = density.mean(dim=2).squeeze(1)  # (BN, W)
    col_density = col_density / col_density.sum(dim=1, keepdim=True)
    col_cdf = torch.cumsum(col_density, dim=1)
    col_cdf = col_cdf / col_cdf[:, -1:].clamp_min(1e-8)
    x_adaptive = _inverse_cdf_sample(col_cdf, out_w)  # (BN, out_w) in [0, W-1]

    # row density (drives the y-warp): average over columns
    row_density = density.mean(dim=3).squeeze(1)  # (BN, H)
    row_density = row_density / row_density.sum(dim=1, keepdim=True)
    row_cdf = torch.cumsum(row_density, dim=1)
    row_cdf = row_cdf / row_cdf[:, -1:].clamp_min(1e-8)
    y_adaptive = _inverse_cdf_sample(row_cdf, out_h)  # (BN, out_h) in [0, H-1]

    x_uniform = torch.linspace(0.0, float(w - 1), out_w, device=density.device).view(1, out_w)
    y_uniform = torch.linspace(0.0, float(h - 1), out_h, device=density.device).view(1, out_h)

    x_final = strength * x_adaptive + (1.0 - strength) * x_uniform.expand(bn, out_w)
    y_final = strength * y_adaptive + (1.0 - strength) * y_uniform.expand(bn, out_h)

    grid_x = x_final.view(bn, 1, out_w).expand(bn, out_h, out_w)
    grid_y = y_final.view(bn, out_h, 1).expand(bn, out_h, out_w)
    # safety net: a degenerate all-zero/uniform density map, or float
    # underflow in the CDF division, should never produce NaN given the
    # clamp_min(1e-6) above, but guard anyway since these coordinates feed
    # directly into grid_sample and the downstream geometry projection.
    grid_x = torch.nan_to_num(grid_x, nan=0.0).clamp(0.0, float(w - 1))
    grid_y = torch.nan_to_num(grid_y, nan=0.0).clamp(0.0, float(h - 1))
    return grid_x, grid_y


class AdaptiveGranularityModule(nn.Module):
    """Combines joint-information-density (image-plane step) and
    depth-significance (depth-direction step) into a single module used by
    LSSV2XAdaptiveTransform.
    """

    def __init__(
        self,
        in_channels: int,
        num_semantic_classes: int = 11,
        num_coarse_depth_bins: int = 16,
        warp_strength: float = 1.0,
        depth_alpha_base: float = 1.5,
        depth_gamma: float = 0.75,
    ) -> None:
        super().__init__()
        self.joint_density = JointInformationDensity(
            in_channels, num_semantic_classes=num_semantic_classes
        )
        self.depth_sig = DepthSignificance(in_channels, num_coarse_bins=num_coarse_depth_bins)
        self.warp_strength = warp_strength
        self.depth_alpha_base = depth_alpha_base
        self.depth_gamma = depth_gamma

    def image_plane_warp(self, feat: torch.Tensor, out_h: int, out_w: int) -> dict:
        info = self.joint_density(feat)
        grid_x, grid_y = build_separable_warp_grid(
            info["h_joint"], out_h, out_w, strength=self.warp_strength
        )
        info["grid_x"] = grid_x
        info["grid_y"] = grid_y
        return info

    def depth_alpha_map(self, feat: torch.Tensor, out_h: int, out_w: int) -> torch.Tensor:
        significance = self.depth_sig(feat)  # (BN, 1, H, W) at feature resolution
        if significance.shape[-2:] != (out_h, out_w):
            significance = F.interpolate(
                significance, size=(out_h, out_w), mode="bilinear", align_corners=False
            )
        # high significance -> smaller alpha (closer to uniform, denser near range)
        # low significance  -> larger alpha (more concentrated toward far range)
        alpha_map = self.depth_alpha_base + self.depth_gamma * (0.5 - significance) * 2.0
        alpha_map = alpha_map.clamp(0.5, 3.0).squeeze(1)  # (BN, out_h, out_w)
        return alpha_map
