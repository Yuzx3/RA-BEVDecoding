# SPDX-FileCopyrightText: Copyright (c) 2026
# SPDX-License-Identifier: MIT

"""Geometry-guided, fixed-budget coarse-to-fine BEV decoder.

The implementation deliberately keeps the external BEV lattice fixed.  It
selects aligned tiles on that lattice, which makes the tensor shapes stable
for single-frame deployment while avoiding dense high-resolution decoding.
"""

from typing import Dict, Sequence, Tuple

import torch
from torch import nn
from torch.nn import functional as F


def _num_groups(channels: int, max_groups: int = 8) -> int:
    """Return a GroupNorm group count that divides ``channels``."""
    for groups in range(min(max_groups, channels), 0, -1):
        if channels % groups == 0:
            return groups
    return 1


class ConvGNAct(nn.Sequential):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        groups: int = 1,
    ) -> None:
        padding = kernel_size // 2
        super().__init__(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size,
                padding=padding,
                groups=groups,
                bias=False,
            ),
            nn.GroupNorm(_num_groups(out_channels), out_channels),
            nn.SiLU(inplace=True),
        )


class DepthwiseSeparableBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.depthwise = ConvGNAct(
            channels, channels, kernel_size=3, groups=channels
        )
        self.pointwise = nn.Sequential(
            nn.Conv2d(channels, channels, 1, bias=False),
            nn.GroupNorm(_num_groups(channels), channels),
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.pointwise(self.depthwise(x)))


class GeometryUtilityHead(nn.Module):
    """Predict task utility for each BEV tile.

    Four static roadside geometry channels are used: normalized longitudinal
    position, normalized lateral position, radial range, and an incidence
    proxy derived from the roadside sensor height.
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        tile_grid: Tuple[int, int],
        xbound: Sequence[float],
        ybound: Sequence[float],
        camera_height: float,
        uncertainty_channels: int = 0,
    ) -> None:
        super().__init__()
        self.tile_grid = tile_grid
        self.uncertainty_channels = int(uncertainty_channels)
        geometry = self._make_geometry(
            tile_grid, xbound, ybound, camera_height
        )
        self.register_buffer("geometry", geometry, persistent=True)
        predictor_channels = in_channels + 4 + 2 * self.uncertainty_channels
        self.predictor = nn.Sequential(
            ConvGNAct(predictor_channels, hidden_channels, kernel_size=1),
            ConvGNAct(hidden_channels, hidden_channels, kernel_size=3),
            nn.Conv2d(hidden_channels, 1, kernel_size=1),
        )

    @staticmethod
    def _make_geometry(
        tile_grid: Tuple[int, int],
        xbound: Sequence[float],
        ybound: Sequence[float],
        camera_height: float,
    ) -> torch.Tensor:
        rows, cols = tile_grid
        x_min, x_max = float(xbound[0]), float(xbound[1])
        y_min, y_max = float(ybound[0]), float(ybound[1])
        x_step = (x_max - x_min) / rows
        y_step = (y_max - y_min) / cols
        x = torch.linspace(
            x_min + 0.5 * x_step, x_max - 0.5 * x_step, rows
        )
        y = torch.linspace(
            y_min + 0.5 * y_step, y_max - 0.5 * y_step, cols
        )
        grid_x = x.view(rows, 1).expand(rows, cols)
        grid_y = y.view(1, cols).expand(rows, cols)

        x_half = max(0.5 * (x_max - x_min), 1e-6)
        y_half = max(0.5 * (y_max - y_min), 1e-6)
        x_norm = (grid_x - 0.5 * (x_min + x_max)) / x_half
        y_norm = (grid_y - 0.5 * (y_min + y_max)) / y_half
        radial = torch.sqrt(grid_x.square() + grid_y.square())
        radial_norm = radial / radial.max().clamp_min(1e-6)
        height = torch.tensor(float(camera_height))
        incidence = height / torch.sqrt(radial.square() + height.square())
        return torch.stack((x_norm, y_norm, radial_norm, incidence), dim=0).unsqueeze(0)

    def forward(
        self,
        x: torch.Tensor,
        uncertainty: torch.Tensor = None,
    ) -> torch.Tensor:
        pooled = F.adaptive_avg_pool2d(x, self.tile_grid)
        geometry = self.geometry.to(dtype=x.dtype).expand(x.shape[0], -1, -1, -1)
        inputs = [pooled, geometry]
        uncertainty_channels = getattr(self, "uncertainty_channels", 0)
        if uncertainty_channels > 0:
            if uncertainty is None:
                uncertainty = x.new_zeros(
                    x.shape[0], uncertainty_channels, *x.shape[-2:]
                )
            if (
                not torch.jit.is_tracing()
                and uncertainty.shape[1] != uncertainty_channels
            ):
                raise ValueError(
                    "expected {} uncertainty channels, got {}".format(
                        uncertainty_channels, uncertainty.shape[1]
                    )
                )
            uncertainty = uncertainty.to(dtype=x.dtype)
            uncertainty_avg = F.adaptive_avg_pool2d(
                uncertainty, self.tile_grid
            )
            uncertainty_max = F.adaptive_max_pool2d(
                uncertainty, self.tile_grid
            )
            inputs.extend((uncertainty_avg, uncertainty_max))
        logits = self.predictor(torch.cat(inputs, dim=1))
        return logits.flatten(1)


class GeometryGuidedBudgetBEV(nn.Module):
    """Fixed-budget BEV decoder with a global coarse and local fine branch."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        bev_shape: Sequence[int] = (128, 128),
        tile_size: int = 8,
        topk: int = 48,
        coarse_scale: int = 2,
        hidden_channels: int = 128,
        utility_channels: int = 32,
        temperature: float = 1.0,
        xbound: Sequence[float] = (0.0, 102.4, 0.8),
        ybound: Sequence[float] = (-51.2, 51.2, 0.8),
        camera_height: float = 6.0,
        uncertainty_channels: int = 0,
        topk_schedule: Sequence[Sequence[float]] = None,
        halo_size: int = 0,
        halo_padding_mode: str = "replicate",
    ) -> None:
        super().__init__()
        height, width = int(bev_shape[0]), int(bev_shape[1])
        if height % tile_size or width % tile_size:
            raise ValueError("bev_shape must be divisible by tile_size")
        if coarse_scale < 1:
            raise ValueError("coarse_scale must be at least one")

        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.bev_shape = (height, width)
        self.tile_size = int(tile_size)
        self.tile_grid = (height // tile_size, width // tile_size)
        self.num_tiles = self.tile_grid[0] * self.tile_grid[1]
        self.topk = int(topk)
        self.coarse_scale = int(coarse_scale)
        self.temperature = float(temperature)
        self.uncertainty_channels = int(uncertainty_channels)
        self.halo_size = int(halo_size)
        self.halo_padding_mode = str(halo_padding_mode)
        if not 1 <= self.topk <= self.num_tiles:
            raise ValueError("topk must be in [1, number of tiles]")
        if self.halo_size < 0:
            raise ValueError("halo_size must be non-negative")
        if self.halo_padding_mode not in ("constant", "reflect", "replicate"):
            raise ValueError(
                "halo_padding_mode must be constant, reflect or replicate"
            )

        # ``topk_schedule`` uses optimizer-forward steps rather than epochs so
        # the decoder does not depend on an MMCV runner hook.  Each entry is
        # [start_step, topk, temperature].  Evaluation/export always uses the
        # final ``topk`` and ``temperature`` configured above.
        self.topk_schedule = []
        for entry in topk_schedule or []:
            if len(entry) != 3:
                raise ValueError(
                    "each topk_schedule entry must be "
                    "[start_step, topk, temperature]"
                )
            start_step, scheduled_topk, scheduled_temperature = entry
            start_step = int(start_step)
            scheduled_topk = int(scheduled_topk)
            scheduled_temperature = float(scheduled_temperature)
            if start_step < 0:
                raise ValueError("topk schedule start_step must be non-negative")
            if not 1 <= scheduled_topk <= self.num_tiles:
                raise ValueError("scheduled topk must be in [1, number of tiles]")
            if scheduled_temperature <= 0:
                raise ValueError("scheduled temperature must be positive")
            self.topk_schedule.append(
                (start_step, scheduled_topk, scheduled_temperature)
            )
        self.topk_schedule.sort(key=lambda item: item[0])
        self.register_buffer(
            "training_step", torch.zeros((), dtype=torch.long), persistent=True
        )

        self.utility_head = GeometryUtilityHead(
            in_channels=self.in_channels,
            hidden_channels=int(utility_channels),
            tile_grid=self.tile_grid,
            xbound=xbound,
            ybound=ybound,
            camera_height=float(camera_height),
            uncertainty_channels=self.uncertainty_channels,
        )
        hidden_channels = int(hidden_channels)
        self.coarse_decoder = nn.Sequential(
            ConvGNAct(self.in_channels, hidden_channels),
            DepthwiseSeparableBlock(hidden_channels),
            DepthwiseSeparableBlock(hidden_channels),
            nn.Conv2d(hidden_channels, self.out_channels, kernel_size=1, bias=False),
            nn.GroupNorm(_num_groups(self.out_channels), self.out_channels),
            nn.SiLU(inplace=True),
        )
        self.fine_decoder = nn.Sequential(
            ConvGNAct(self.in_channels, hidden_channels),
            DepthwiseSeparableBlock(hidden_channels),
            nn.Conv2d(hidden_channels, self.out_channels, kernel_size=1, bias=False),
            nn.GroupNorm(_num_groups(self.out_channels), self.out_channels),
            nn.SiLU(inplace=True),
        )
        self.fine_skip = nn.Conv2d(
            self.in_channels, self.out_channels, kernel_size=1, bias=False
        )

    def _to_tiles(self, x: torch.Tensor) -> torch.Tensor:
        batch, channels, height, width = x.shape
        tile = self.tile_size
        rows, cols = self.tile_grid
        return (
            x.reshape(batch, channels, rows, tile, cols, tile)
            .permute(0, 2, 4, 1, 3, 5)
            .reshape(batch, self.num_tiles, channels, tile, tile)
        )

    def _from_tiles(self, x: torch.Tensor) -> torch.Tensor:
        batch, _, channels, _, _ = x.shape
        tile = self.tile_size
        rows, cols = self.tile_grid
        return (
            x.reshape(batch, rows, cols, channels, tile, tile)
            .permute(0, 3, 1, 4, 2, 5)
            .reshape(batch, channels, rows * tile, cols * tile)
        )

    @staticmethod
    def _gather_tiles(x: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        gather_index = indices[:, :, None, None, None].expand(
            -1, -1, x.shape[2], x.shape[3], x.shape[4]
        )
        return torch.gather(x, dim=1, index=gather_index)

    def _extract_selected_patches(
        self, x: torch.Tensor, indices: torch.Tensor
    ) -> torch.Tensor:
        """Extract selected tiles with optional full-resolution context halo.

        The unfolded patch order is identical to ``_to_tiles`` (row-major on
        the 16x16 tile grid).  Only the selected K patches are decoded.  The
        halo is cropped after local decoding, so the external BEV lattice and
        the exact number of scattered core tiles remain unchanged.
        """
        if self.halo_size == 0:
            return self._gather_tiles(self._to_tiles(x), indices)

        halo = self.halo_size
        patch_size = self.tile_size + 2 * halo
        if self.halo_padding_mode == "constant":
            padded = F.pad(x, (halo, halo, halo, halo), mode="constant")
        else:
            padded = F.pad(
                x,
                (halo, halo, halo, halo),
                mode=self.halo_padding_mode,
            )
        patches = F.unfold(
            padded,
            kernel_size=patch_size,
            stride=self.tile_size,
        )
        batch, _, num_tiles = patches.shape
        if not torch.jit.is_tracing() and num_tiles != self.num_tiles:
            raise RuntimeError(
                "halo extraction produced {} tiles, expected {}".format(
                    num_tiles, self.num_tiles
                )
            )
        patches = (
            patches.transpose(1, 2)
            .contiguous()
            .reshape(
                batch,
                num_tiles,
                self.in_channels,
                patch_size,
                patch_size,
            )
        )
        return self._gather_tiles(patches, indices)

    def _straight_through_mask(
        self,
        logits: torch.Tensor,
        indices: torch.Tensor,
        topk: int,
        temperature: float,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        hard = torch.zeros_like(logits).scatter(1, indices, 1.0)
        soft = torch.softmax(logits / max(temperature, 1e-6), dim=1)
        soft = soft * float(topk)
        straight_through = hard + soft - soft.detach()
        return straight_through, soft

    def _current_budget(self) -> Tuple[int, float]:
        """Return the training curriculum budget and temperature."""
        topk = self.topk
        temperature = self.temperature
        if self.training and self.topk_schedule and not torch.jit.is_tracing():
            step = int(self.training_step.item())
            for start_step, scheduled_topk, scheduled_temperature in self.topk_schedule:
                if step < start_step:
                    break
                topk = scheduled_topk
                temperature = scheduled_temperature
        return topk, temperature

    def forward(
        self,
        x: torch.Tensor,
        uncertainty: torch.Tensor = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        if not torch.jit.is_tracing() and tuple(x.shape[-2:]) != self.bev_shape:
            raise ValueError(
                "adaptive BEV expected spatial shape {}, got {}".format(
                    self.bev_shape, tuple(x.shape[-2:])
                )
            )

        logits = self.utility_head(x, uncertainty=uncertainty)
        current_topk, current_temperature = self._current_budget()
        indices = torch.topk(
            logits, current_topk, dim=1, sorted=False
        ).indices
        selection_mask, soft_mask = self._straight_through_mask(
            logits,
            indices,
            topk=current_topk,
            temperature=current_temperature,
        )

        coarse_input = F.avg_pool2d(
            x, kernel_size=self.coarse_scale, stride=self.coarse_scale
        )
        coarse = self.coarse_decoder(coarse_input)
        coarse = F.interpolate(
            coarse, size=self.bev_shape, mode="bilinear", align_corners=False
        )

        selected_input = self._extract_selected_patches(x, indices)
        batch, selected, channels, patch_h, patch_w = selected_input.shape
        selected_input = selected_input.reshape(
            batch * selected, channels, patch_h, patch_w
        )
        fine = self.fine_decoder(selected_input) + self.fine_skip(selected_input)
        if self.halo_size > 0:
            halo = self.halo_size
            tile = self.tile_size
            fine = fine[:, :, halo : halo + tile, halo : halo + tile]
        fine = fine.reshape(
            batch,
            selected,
            self.out_channels,
            self.tile_size,
            self.tile_size,
        )

        coarse_tiles = self._to_tiles(coarse)
        selected_coarse = self._gather_tiles(coarse_tiles, indices)
        selected_gate = torch.gather(selection_mask, 1, indices)
        delta = (fine - selected_coarse) * selected_gate[:, :, None, None, None]
        scatter_index = indices[:, :, None, None, None].expand_as(delta)
        delta_tiles = torch.zeros_like(coarse_tiles).scatter(
            1, scatter_index, delta
        )
        output = coarse + self._from_tiles(delta_tiles)

        probability = torch.softmax(logits, dim=1)
        entropy = -(probability * probability.clamp_min(1e-8).log()).sum(dim=1)
        auxiliary = {
            "utility_logits": logits,
            "tile_indices": indices,
            "soft_mask": soft_mask,
            "selection_entropy": entropy.mean(),
            "current_topk": logits.new_tensor(float(current_topk)),
            "current_temperature": logits.new_tensor(
                float(current_temperature)
            ),
            "halo_size": logits.new_tensor(float(self.halo_size)),
            "fine_patch_size": logits.new_tensor(
                float(self.tile_size + 2 * self.halo_size)
            ),
        }
        if uncertainty is not None:
            auxiliary["uncertainty_mean"] = uncertainty.mean()
        if self.training and self.topk_schedule and not torch.jit.is_tracing():
            self.training_step.add_(1)
        return output, auxiliary
