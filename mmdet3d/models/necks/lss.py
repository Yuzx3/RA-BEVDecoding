from typing import List, Tuple

import torch
from torch import nn
from torch.nn import functional as F

from mmdet.models import NECKS

__all__ = ["DepthwiseSeparableConv2d", "LSSFPN"]


class DepthwiseSeparableConv2d(nn.Module):
    """Linear depthwise + pointwise replacement for a dense 3x3 conv.

    No activation or normalization is inserted between the two convolutions,
    which lets an existing dense kernel be approximated with a per-input-
    channel rank-1 SVD. The original following BN/ReLU layers stay unchanged.
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.depthwise = nn.Conv2d(
            channels,
            channels,
            kernel_size=3,
            padding=1,
            groups=channels,
            bias=False,
        )
        self.pointwise = nn.Conv2d(
            channels,
            channels,
            kernel_size=1,
            bias=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pointwise(self.depthwise(x))


@NECKS.register_module()
class LSSFPN(nn.Module):
    """LSS decoder neck with an optional fast separable-conv path.

    ``separable=False`` is exactly the original implementation. Setting
    ``separable=True`` preserves all input/output tensor shapes and replaces
    only the two 256->256 dense 3x3 convolutions in the decoder neck.
    """

    def __init__(
        self,
        in_indices: Tuple[int, int],
        in_channels: Tuple[int, int],
        out_channels: int,
        scale_factor: int = 1,
        separable: bool = False,
    ) -> None:
        super().__init__()
        self.in_indices = in_indices
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.scale_factor = scale_factor
        self.separable = separable

        spatial_conv = (
            DepthwiseSeparableConv2d(out_channels)
            if separable
            else nn.Conv2d(
                out_channels, out_channels, 3, padding=1, bias=False
            )
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(
                in_channels[0] + in_channels[1],
                out_channels,
                1,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(True),
            spatial_conv,
            nn.BatchNorm2d(out_channels),
            nn.ReLU(True),
        )

        if scale_factor > 1:
            upsample_spatial_conv = (
                DepthwiseSeparableConv2d(out_channels)
                if separable
                else nn.Conv2d(
                    out_channels, out_channels, 3, padding=1, bias=False
                )
            )
            self.upsample = nn.Sequential(
                nn.Upsample(
                    scale_factor=scale_factor,
                    mode="bilinear",
                    align_corners=True,
                ),
                upsample_spatial_conv,
                nn.BatchNorm2d(out_channels),
                nn.ReLU(True),
            )

    def forward(self, x: List[torch.Tensor]) -> torch.Tensor:
        x1 = x[self.in_indices[0]]
        assert x1.shape[1] == self.in_channels[0]

        x2 = x[self.in_indices[1]]
        assert x2.shape[1] == self.in_channels[1]

        x1 = F.interpolate(
            x1,
            size=x2.shape[-2:],
            mode="bilinear",
            align_corners=True,
        )
        x = torch.cat([x1, x2], dim=1)

        x = self.fuse(x)
        if self.scale_factor > 1:
            x = self.upsample(x)
        return x

