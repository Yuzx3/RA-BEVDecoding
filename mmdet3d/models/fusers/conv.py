from typing import List

import torch
import torch.nn.functional as F
from torch import nn

from mmdet3d.models.builder import FUSERS

__all__ = ["ConvFuser"]


@FUSERS.register_module()
class ConvFuser(nn.Sequential):
    """Fuse multi-sensor BEV features after spatial alignment.

    When camera and LiDAR BEV features have different spatial resolutions,
    smaller feature maps are bilinearly upsampled to the largest resolution
    before concatenation.

    Example:
        Camera: [B, 80, 128, 128]
        LiDAR : [B, 64, 256, 256]

        Both are aligned to 256x256, concatenated into 144 channels, and
        projected to ``out_channels``.
    """

    def __init__(
        self,
        in_channels: List[int],
        out_channels: int,
    ) -> None:
        if not isinstance(in_channels, (list, tuple)):
            raise TypeError(
                "in_channels must be a list or tuple, "
                f"but got {type(in_channels).__name__}"
            )

        if len(in_channels) == 0:
            raise ValueError("in_channels must contain at least one value")

        if any(channel <= 0 for channel in in_channels):
            raise ValueError(
                f"All input channel values must be positive: {in_channels}"
            )

        if out_channels <= 0:
            raise ValueError(
                f"out_channels must be positive, got {out_channels}"
            )

        super().__init__(
            nn.Conv2d(
                in_channels=sum(in_channels),
                out_channels=out_channels,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

        self.in_channels = list(in_channels)
        self.out_channels = out_channels
        self._shape_printed = False

    def forward(
        self,
        inputs: List[torch.Tensor],
    ) -> torch.Tensor:
        if not isinstance(inputs, (list, tuple)):
            raise TypeError(
                "ConvFuser inputs must be a list or tuple of tensors, "
                f"but got {type(inputs).__name__}"
            )

        if len(inputs) != len(self.in_channels):
            raise ValueError(
                f"Expected {len(self.in_channels)} input features, "
                f"but received {len(inputs)}"
            )

        for index, (feature, expected_channels) in enumerate(
            zip(inputs, self.in_channels)
        ):
            if not isinstance(feature, torch.Tensor):
                raise TypeError(
                    f"Input feature {index} is not a tensor: "
                    f"{type(feature).__name__}"
                )

            if feature.ndim != 4:
                raise ValueError(
                    f"Input feature {index} must have shape [B, C, H, W], "
                    f"but got {tuple(feature.shape)}"
                )

            if feature.shape[1] != expected_channels:
                raise ValueError(
                    f"Input feature {index} has {feature.shape[1]} channels, "
                    f"but config expects {expected_channels}"
                )

        # Print once per process to confirm the camera/LiDAR feature sizes.
        if not self._shape_printed:
            print(
                "ConvFuser input shapes:",
                [tuple(feature.shape) for feature in inputs],
                flush=True,
            )
            self._shape_printed = True

        # Select the largest spatial resolution among all sensor features.
        target_height = max(feature.shape[-2] for feature in inputs)
        target_width = max(feature.shape[-1] for feature in inputs)
        target_size = (target_height, target_width)

        aligned_inputs = []

        for feature in inputs:
            if feature.shape[-2:] != target_size:
                feature = F.interpolate(
                    feature,
                    size=target_size,
                    mode="bilinear",
                    align_corners=False,
                )

            aligned_inputs.append(feature)

        fused_feature = torch.cat(aligned_inputs, dim=1)

        return super().forward(fused_feature)