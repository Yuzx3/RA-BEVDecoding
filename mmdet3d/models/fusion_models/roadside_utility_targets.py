# SPDX-FileCopyrightText: Copyright (c) 2026
# SPDX-License-Identifier: MIT

"""Training-only targets for roadside fixed-budget BEV allocation."""

from typing import Sequence, Tuple

import torch
from torch.nn import functional as F


def _box_tensor_and_centers(boxes):
    """Accept MMDet3D boxes or a raw [N, >=7] tensor."""
    if hasattr(boxes, "tensor"):
        tensor = boxes.tensor
        centers = boxes.gravity_center
    else:
        tensor = boxes
        centers = tensor[:, :3]
    return tensor, centers


@torch.no_grad()
def build_roadside_tile_targets(
    gt_bboxes_3d,
    gt_labels_3d,
    tile_grid: Tuple[int, int],
    xbound: Sequence[float],
    ybound: Sequence[float],
    uncertainty: torch.Tensor = None,
    class_weights: Sequence[float] = None,
    base_sigma: float = 0.75,
    distance_weight: float = 0.20,
    uncertainty_weight: float = 0.15,
    truncate_sigma: float = 3.0,
    reference_tensor: torch.Tensor = None,
    return_box_target: bool = False,
    box_use_edge_midpoints: bool = True,
    box_corner_weight: float = 1.0,
    box_edge_weight: float = 0.5,
    box_boundary_dilation: int = 0,
):
    """Build soft utility, center and rotated-box boundary targets.

    The layout follows ``GeometryUtilityHead``: rows are longitudinal x and
    columns are lateral y.  Uncertainty only increases the target weight near
    foreground objects; uncertain background is not marked as positive.
    """
    if gt_bboxes_3d is None or gt_labels_3d is None:
        raise ValueError("GT boxes and labels are required for auto targets")
    if len(gt_bboxes_3d) != len(gt_labels_3d):
        raise ValueError("GT box and label batch sizes must match")
    if int(box_boundary_dilation) < 0:
        raise ValueError("box_boundary_dilation must be non-negative")
    if float(box_corner_weight) < 0 or float(box_edge_weight) < 0:
        raise ValueError("box boundary weights must be non-negative")

    rows, cols = int(tile_grid[0]), int(tile_grid[1])
    x_min, x_max = float(xbound[0]), float(xbound[1])
    y_min, y_max = float(ybound[0]), float(ybound[1])
    tile_x = (x_max - x_min) / rows
    tile_y = (y_max - y_min) / cols
    max_range = max((x_max * x_max + max(abs(y_min), abs(y_max)) ** 2) ** 0.5, 1e-6)

    if uncertainty is not None:
        device = uncertainty.device
        dtype = uncertainty.dtype
        uncertainty_tiles = F.adaptive_avg_pool2d(
            uncertainty.float().mean(dim=1, keepdim=True), (rows, cols)
        )[:, 0]
    else:
        if reference_tensor is not None:
            device = reference_tensor.device
            dtype = reference_tensor.dtype
        else:
            first_tensor, _ = _box_tensor_and_centers(gt_bboxes_3d[0])
            device = first_tensor.device
            dtype = first_tensor.dtype
        uncertainty_tiles = None

    targets = torch.zeros(
        len(gt_bboxes_3d), rows, cols, device=device, dtype=torch.float32
    )
    center_targets = torch.zeros_like(targets)
    box_targets = torch.zeros_like(targets)
    grid_r = torch.arange(rows, device=device, dtype=torch.float32).view(rows, 1)
    grid_c = torch.arange(cols, device=device, dtype=torch.float32).view(1, cols)
    weights = None
    max_center_weight = 1.0
    if class_weights is not None:
        max_center_weight = max(float(value) for value in class_weights)
        weights = torch.as_tensor(class_weights, device=device, dtype=torch.float32)

    for batch_index, (boxes, labels) in enumerate(
        zip(gt_bboxes_3d, gt_labels_3d)
    ):
        box_tensor, centers = _box_tensor_and_centers(boxes)
        if box_tensor.numel() == 0:
            continue
        centers = centers.to(device=device, dtype=torch.float32)
        box_tensor = box_tensor.to(device=device, dtype=torch.float32)
        labels = labels.to(device=device, dtype=torch.long)
        valid = (
            (centers[:, 0] >= x_min)
            & (centers[:, 0] < x_max)
            & (centers[:, 1] >= y_min)
            & (centers[:, 1] < y_max)
        )
        centers = centers[valid]
        box_tensor = box_tensor[valid]
        labels = labels[valid]

        if centers.numel() == 0:
            continue
        row_float = (centers[:, 0] - x_min) / tile_x - 0.5
        col_float = (centers[:, 1] - y_min) / tile_y - 0.5
        row_index = torch.floor(row_float + 0.5).long().clamp(0, rows - 1)
        col_index = torch.floor(col_float + 0.5).long().clamp(0, cols - 1)

        # Adapt each Gaussian to the object footprint, while retaining at
        # least one neighboring tile for sub-tile objects and boundaries.
        footprint_sigma = 0.5 * torch.maximum(
            box_tensor[:, 3].abs() / tile_x,
            box_tensor[:, 4].abs() / tile_y,
        )
        sigma = footprint_sigma.clamp_min(float(base_sigma))
        distance_square = (
            (grid_r.unsqueeze(0) - row_float[:, None, None]).square()
            + (grid_c.unsqueeze(0) - col_float[:, None, None]).square()
        )
        gaussian = torch.exp(
            -0.5 * distance_square / sigma[:, None, None].square()
        )
        threshold = gaussian.new_tensor(
            -0.5 * truncate_sigma * truncate_sigma
        ).exp()
        gaussian = torch.where(
            gaussian >= threshold, gaussian, torch.zeros_like(gaussian)
        )

        class_weight = torch.ones_like(row_float)
        if weights is not None and len(weights) > 0:
            valid_label = (labels >= 0) & (labels < len(weights))
            safe_labels = labels.clamp(0, len(weights) - 1)
            class_weight = torch.where(
                valid_label, weights[safe_labels], class_weight
            )
        radial = torch.sqrt(
            centers[:, 0].square() + centers[:, 1].square()
        )
        difficulty_weight = 1.0 + float(distance_weight) * (
            radial / max_range
        ).clamp(0, 1)
        if uncertainty_tiles is not None:
            sampled_uncertainty = uncertainty_tiles[
                batch_index, row_index, col_index
            ].clamp(0, 1)
            difficulty_weight = difficulty_weight * (
                1.0 + float(uncertainty_weight) * sampled_uncertainty
            )
        gaussian = (
            gaussian
            * class_weight[:, None, None]
            * difficulty_weight[:, None, None]
        ).clamp(0, 1)
        targets[batch_index] = gaussian.max(dim=0).values

        flat_center_index = row_index * cols + col_index
        center_flat = center_targets[batch_index].view(-1)
        center_flat.scatter_add_(0, flat_center_index, class_weight)
        center_flat.clamp_(max=max_center_weight)

        # Rotated Box Support Coverage (RBSC): explicitly supervise tiles at
        # the four BEV corners and, optionally, four edge midpoints.  This is
        # complementary to center coverage and directly targets the context
        # needed for accurate box size/yaw regression at strict IoU.
        half_length = 0.5 * box_tensor[:, 3].abs()
        half_width = 0.5 * box_tensor[:, 4].abs()
        local_x = torch.stack(
            (half_length, half_length, -half_length, -half_length), dim=1
        )
        local_y = torch.stack(
            (half_width, -half_width, -half_width, half_width), dim=1
        )
        anchor_weight_values = [float(box_corner_weight)] * 4
        if box_use_edge_midpoints:
            local_x = torch.cat(
                (
                    local_x,
                    torch.stack(
                        (
                            half_length,
                            -half_length,
                            torch.zeros_like(half_length),
                            torch.zeros_like(half_length),
                        ),
                        dim=1,
                    ),
                ),
                dim=1,
            )
            local_y = torch.cat(
                (
                    local_y,
                    torch.stack(
                        (
                            torch.zeros_like(half_width),
                            torch.zeros_like(half_width),
                            half_width,
                            -half_width,
                        ),
                        dim=1,
                    ),
                ),
                dim=1,
            )
            anchor_weight_values.extend([float(box_edge_weight)] * 4)

        yaw = box_tensor[:, 6]
        cosine = torch.cos(yaw)[:, None]
        sine = torch.sin(yaw)[:, None]
        anchor_x = centers[:, 0, None] + cosine * local_x - sine * local_y
        anchor_y = centers[:, 1, None] + sine * local_x + cosine * local_y
        anchor_valid = (
            (anchor_x >= x_min)
            & (anchor_x < x_max)
            & (anchor_y >= y_min)
            & (anchor_y < y_max)
        )
        anchor_row = torch.floor((anchor_x - x_min) / tile_x).long()
        anchor_col = torch.floor((anchor_y - y_min) / tile_y).long()
        anchor_row = anchor_row.clamp(0, rows - 1)
        anchor_col = anchor_col.clamp(0, cols - 1)
        anchor_base_weight = torch.as_tensor(
            anchor_weight_values, device=device, dtype=torch.float32
        ).view(1, -1)
        anchor_weight = class_weight[:, None] * anchor_base_weight
        flat_anchor_index = (anchor_row * cols + anchor_col)[anchor_valid]
        flat_anchor_weight = anchor_weight.expand_as(anchor_x)[anchor_valid]
        if flat_anchor_index.numel() > 0:
            box_flat = box_targets[batch_index].view(-1)
            box_flat.scatter_add_(
                0, flat_anchor_index.reshape(-1), flat_anchor_weight.reshape(-1)
            )
            max_box_weight = max_center_weight * max(
                float(box_corner_weight), float(box_edge_weight), 1.0
            )
            box_flat.clamp_(max=max_box_weight)

    dilation = int(box_boundary_dilation)
    if dilation > 0:
        kernel_size = 2 * dilation + 1
        box_targets = F.max_pool2d(
            box_targets.unsqueeze(1),
            kernel_size=kernel_size,
            stride=1,
            padding=dilation,
        )[:, 0]

    result = (
        targets.to(dtype=dtype).flatten(1),
        center_targets.to(dtype=dtype).flatten(1),
    )
    if return_box_target:
        result = result + (box_targets.to(dtype=dtype).flatten(1),)
    return result


def quality_focal_binary_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    gamma: float = 2.0,
    positive_weight: float = 2.0,
    positive_threshold: float = 0.05,
) -> torch.Tensor:
    """Quality-focal BCE for sparse, soft tile-utility targets."""
    # Keep the auxiliary loss in FP32 even when the detector runs under AMP.
    loss_logits = logits.float()
    target = target.float()
    probability = torch.sigmoid(loss_logits)
    bce = F.binary_cross_entropy_with_logits(
        loss_logits, target, reduction="none"
    )
    modulating = (target - probability).abs().pow(float(gamma))
    weights = torch.where(
        target > float(positive_threshold),
        loss_logits.new_tensor(float(positive_weight)),
        loss_logits.new_tensor(1.0),
    )
    return (bce * modulating * weights).mean()


def center_coverage_loss(
    logits: torch.Tensor, center_target: torch.Tensor
) -> torch.Tensor:
    """Encourage every occupied GT-center tile to receive high utility."""
    loss_logits = logits.float()
    center_target = center_target.float()
    positive = center_target > 0
    if not bool(positive.any()):
        return loss_logits.sum() * 0.0
    weights = center_target[positive].clamp_min(1.0)
    return (
        F.softplus(-loss_logits[positive]) * weights
    ).sum() / weights.sum()


def box_coverage_loss(
    logits: torch.Tensor, box_target: torch.Tensor
) -> torch.Tensor:
    """Raise utility at rotated GT corners/edges for strict localization."""
    loss_logits = logits.float()
    box_target = box_target.float()
    positive = box_target > 0
    if not bool(positive.any()):
        return loss_logits.sum() * 0.0
    weights = box_target[positive].clamp_min(0.25)
    return (
        F.softplus(-loss_logits[positive]) * weights
    ).sum() / weights.sum()


@torch.no_grad()
def selected_center_recall(
    indices: torch.Tensor, center_target: torch.Tensor
) -> torch.Tensor:
    """Fraction of GT-center tiles covered by the current hard Top-K mask."""
    selected = torch.zeros_like(center_target).scatter(1, indices, 1.0)
    centers = center_target > 0
    denominator = centers.sum()
    if int(denominator.item()) == 0:
        return center_target.new_tensor(1.0)
    return (selected.bool() & centers).sum().to(center_target.dtype) / denominator


@torch.no_grad()
def selected_box_recall(
    indices: torch.Tensor, box_target: torch.Tensor
) -> torch.Tensor:
    """Fraction of occupied rotated-box support tiles selected by hard Top-K."""
    selected = torch.zeros_like(box_target).scatter(1, indices, 1.0)
    support = box_target > 0
    denominator = support.sum()
    if int(denominator.item()) == 0:
        return box_target.new_tensor(1.0)
    return (selected.bool() & support).sum().to(box_target.dtype) / denominator
