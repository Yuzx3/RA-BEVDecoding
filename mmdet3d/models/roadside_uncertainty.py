# SPDX-FileCopyrightText: Copyright (c) 2026
# SPDX-License-Identifier: MIT

"""Single-frame roadside observation uncertainty utilities."""

import math
from typing import Sequence, Tuple

import torch
from torch import nn


def build_camera_uncertainty_samples(
    depth: torch.Tensor,
    geometry: torch.Tensor,
    max_bev_range: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build weighted camera uncertainty samples before BEV pooling.

    Args:
        depth: Depth probabilities with shape ``[B, N, D, H, W]``.
        geometry: Frustum samples in BEV coordinates, ``[B,N,D,H,W,3]``.
        max_bev_range: Range used to normalize projected spatial variance.

    Returns:
        Weighted entropy/projected-variance samples and probability mass,
        both ready to be passed through the same BEV pooling operation.
    """
    if depth.ndim != 5 or geometry.ndim != 6:
        raise ValueError("invalid depth or geometry rank")
    if tuple(depth.shape) != tuple(geometry.shape[:-1]):
        raise ValueError("depth and geometry shapes do not match")

    probability = depth.clamp_min(1e-8)
    entropy = -(probability * probability.log()).sum(dim=2)
    entropy = entropy / max(math.log(depth.shape[2]), 1e-6)

    geometry_xy = torch.nan_to_num(
        geometry[..., :2], nan=0.0, posinf=0.0, neginf=0.0
    )
    mean_xy = (depth[..., None] * geometry_xy).sum(dim=2, keepdim=True)
    squared_residual = (geometry_xy - mean_xy).square().sum(dim=-1)
    variance_normalizer = max(math.log1p(float(max_bev_range) ** 2), 1e-6)
    projected_residual = torch.log1p(squared_residual) / variance_normalizer
    projected_residual = projected_residual.clamp(0.0, 1.0)

    entropy_samples = entropy[:, :, None].expand_as(depth)
    uncertainty = torch.stack((entropy_samples, projected_residual), dim=-1)
    mass = depth[..., None]
    return mass * uncertainty, mass


class LidarPillarUncertainty(nn.Module):
    """Compute density and statistical uncertainty for hard LiDAR pillars."""

    def __init__(
        self,
        output_shape: Sequence[int],
        voxel_size: Sequence[float],
        max_num_points: int,
        density_range_scale: float = 30.0,
        minimum_expected_points: float = 2.0,
        density_temperature: float = 0.5,
        scatter_scale: float = 4.0,
    ) -> None:
        super().__init__()
        self.output_shape = (int(output_shape[0]), int(output_shape[1]))
        self.max_num_points = int(max_num_points)
        self.density_range_scale = float(density_range_scale)
        self.minimum_expected_points = float(minimum_expected_points)
        self.density_temperature = float(density_temperature)
        self.scatter_scale = float(scatter_scale)
        voxel_scale = torch.tensor(voxel_size[:3], dtype=torch.float32).square()
        self.register_buffer(
            "voxel_variance_scale", voxel_scale.clamp_min(1e-6), persistent=True
        )

    def _empty_canvas(
        self, reference: torch.Tensor, batch_size: int
    ) -> torch.Tensor:
        height, width = self.output_shape
        density = reference.new_ones((batch_size, height, width))
        scatter = reference.new_zeros((batch_size, height, width))
        return torch.stack((density, scatter), dim=1)

    def forward(
        self,
        features: torch.Tensor,
        sizes: torch.Tensor,
        coordinates: torch.Tensor,
        batch_size: int,
    ) -> torch.Tensor:
        if not isinstance(sizes, torch.Tensor) or sizes.numel() == 0:
            return self._empty_canvas(features, batch_size)
        if features.ndim != 3:
            raise ValueError(
                "LiDAR uncertainty requires unreduced hard-voxel features"
            )

        point_count = sizes.to(dtype=features.dtype).clamp_min(1.0)
        max_points = features.shape[1]
        valid = torch.arange(max_points, device=features.device)[None]
        valid = valid < sizes[:, None]
        valid_float = valid.to(dtype=features.dtype)

        xyz = features[..., :3]
        mean_xyz = (xyz * valid_float[..., None]).sum(dim=1)
        mean_xyz = mean_xyz / point_count[:, None]
        centered = xyz - mean_xyz[:, None]
        variance = (centered.square() * valid_float[..., None]).sum(dim=1)
        variance = variance / point_count[:, None]

        radial_range = mean_xyz[:, :2].square().sum(dim=-1).sqrt()
        range_ratio = radial_range / max(self.density_range_scale, 1e-6)
        expected = self.max_num_points / (1.0 + range_ratio.square())
        expected = expected.clamp(
            min=self.minimum_expected_points,
            max=float(self.max_num_points),
        )
        relative_density = point_count / expected
        density_uncertainty = torch.exp(
            -relative_density / max(self.density_temperature, 1e-6)
        )

        variance_scale = self.voxel_variance_scale.to(dtype=features.dtype)
        normalized_variance = (variance / variance_scale).mean(dim=-1)
        standard_error = normalized_variance / point_count
        scatter_uncertainty = 1.0 - torch.exp(
            -self.scatter_scale * standard_error
        )
        scatter_uncertainty = scatter_uncertainty.clamp(0.0, 1.0)

        height, width = self.output_shape
        density_canvas = features.new_ones((batch_size, height * width))
        scatter_canvas = features.new_zeros((batch_size, height * width))
        for batch_index in range(batch_size):
            batch_mask = coordinates[:, 0] == batch_index
            current_coords = coordinates[batch_mask]
            if current_coords.numel() == 0:
                continue
            rows = current_coords[:, 1].long()
            cols = current_coords[:, 2].long()
            inside = (rows >= 0) & (rows < height) & (cols >= 0) & (cols < width)
            flat_indices = rows[inside] * width + cols[inside]
            density_canvas[batch_index, flat_indices] = density_uncertainty[
                batch_mask
            ][inside]
            scatter_canvas[batch_index, flat_indices] = scatter_uncertainty[
                batch_mask
            ][inside]

        density_canvas = density_canvas.view(batch_size, height, width)
        scatter_canvas = scatter_canvas.view(batch_size, height, width)
        return torch.stack((density_canvas, scatter_canvas), dim=1)

