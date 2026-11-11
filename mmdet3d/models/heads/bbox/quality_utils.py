"""Numerically stable helpers for CenterHead localization quality."""

import torch


def calibrate_quality_scores(
    heatmap,
    quality_logits,
    alpha,
    fusion="product",
):
    """融合分类热图与定位质量图。

    Args:
        heatmap: [B, C, H, W]，已经经过sigmoid的分类分数。
        quality_logits: [B, 1, H, W]，质量分支原始输出。
        alpha: [1, C, 1, 1]，每个类别的质量融合强度。
        fusion: product、linear或geometric。

    Returns:
        校准后的分类热图，尺寸不变。
    """
    quality = quality_logits.sigmoid().clamp(
        min=1e-4,
        max=1.0,
    )

    if fusion == "product":
        # 保守融合，只降低低质量框分数，不抬高误检分数
        return heatmap * quality.pow(alpha)

    if fusion == "linear":
        return heatmap * (
            (1.0 - alpha) + alpha * quality
        )

    if fusion == "geometric":
        return torch.exp(
            (1.0 - alpha)
            * torch.log(heatmap.clamp_min(1e-4))
            + alpha
            * torch.log(quality)
        )

    raise ValueError(
        "fusion must be product, geometric, or linear"
    )


def decode_center_codes_to_bev_xyxyr(
    box_codes,
    inds,
    feature_width,
    out_size_factor,
    voxel_size,
    pc_range,
    norm_bbox=True,
):
    """将CenterHead回归编码还原为旋转BEV框。

    Args:
        box_codes: [B, M, 10]，CenterHead回归结果。
        inds: [B, M]，GT中心在特征图中的索引。
        feature_width: 特征图宽度。
        out_size_factor: CenterHead输出下采样倍数。
        voxel_size: 点云体素尺寸。
        pc_range: 点云范围。
        norm_bbox: dim是否使用log编码。

    Returns:
        [B, M, 5]，格式为[x1, y1, x2, y2, yaw]。
    """
    voxel_size = box_codes.new_tensor(
        voxel_size[:2]
    )
    pc_range = box_codes.new_tensor(
        pc_range[:2]
    )

    base_x = torch.div(
        inds,
        feature_width,
        rounding_mode="floor",
    ).to(box_codes.dtype)

    base_y = torch.remainder(
        inds,
        feature_width,
    ).to(box_codes.dtype)

    center_x = (
        (base_x + box_codes[..., 0])
        * float(out_size_factor)
        * voxel_size[0]
        + pc_range[0]
    )

    center_y = (
        (base_y + box_codes[..., 1])
        * float(out_size_factor)
        * voxel_size[1]
        + pc_range[1]
    )

    if norm_bbox:
        dims = box_codes[..., 3:6].clamp(
            min=-5.0,
            max=5.0,
        ).exp()
    else:
        dims = box_codes[..., 3:6].clamp_min(
            1e-3
        )

    yaw = torch.atan2(
        box_codes[..., 6],
        box_codes[..., 7],
    )

    boxes = torch.stack(
        [
            center_x,
            center_y,
            dims[..., 0],
            dims[..., 1],
            yaw,
        ],
        dim=-1,
    )

    boxes = torch.nan_to_num(
        boxes,
        nan=0.0,
        posinf=1e4,
        neginf=-1e4,
    )

    half_size = boxes[..., 2:4] * 0.5

    return torch.cat(
        [
            boxes[..., 0:2] - half_size,
            boxes[..., 0:2] + half_size,
            boxes[..., 4:5],
        ],
        dim=-1,
    )


def fallback_aligned_bev_iou(
    pred_boxes,
    target_boxes,
):
    """CPU环境下的IoU回退计算。

    GPU训练时使用CUDA旋转BEV IoU。这里主要用于测试和
    CUDA算子不可用时的数值回退。
    """
    left_top = torch.maximum(
        pred_boxes[:, :2],
        target_boxes[:, :2],
    )

    right_bottom = torch.minimum(
        pred_boxes[:, 2:4],
        target_boxes[:, 2:4],
    )

    intersection = (
        right_bottom - left_top
    ).clamp_min(0).prod(dim=1)

    pred_area = (
        pred_boxes[:, 2:4]
        - pred_boxes[:, :2]
    ).clamp_min(0).prod(dim=1)

    target_area = (
        target_boxes[:, 2:4]
        - target_boxes[:, :2]
    ).clamp_min(0).prod(dim=1)

    union = (
        pred_area
        + target_area
        - intersection
    ).clamp_min(1e-6)

    axis_iou = intersection / union

    # BEV框的旋转具有π周期性，因此使用2倍角
    orientation = 0.5 * (
        torch.cos(
            2.0
            * (
                pred_boxes[:, 4]
                - target_boxes[:, 4]
            )
        )
        + 1.0
    )

    return (
        axis_iou
        * orientation.clamp(0, 1)
    ).clamp(0, 1)