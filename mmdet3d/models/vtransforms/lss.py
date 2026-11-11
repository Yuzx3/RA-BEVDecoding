# SPDX-FileCopyrightText: Copyright (c) 2023 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT
#
# Permission is hereby granted, free of charge, to any person obtaining a
# copy of this software and associated documentation files (the "Software"),
# to deal in the Software without restriction, including without limitation
# the rights to use, copy, modify, merge, publish, distribute, sublicense,
# and/or sell copies of the Software, and to permit persons to whom the
# Software is furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
# THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
# FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
# DEALINGS IN THE SOFTWARE.

from typing import Tuple

from mmcv.runner import force_fp32
from torch import nn
from torch.nn import functional as F

from mmdet3d.models.builder import VTRANSFORMS
from mmdet3d.models.roadside_uncertainty import (
    build_camera_uncertainty_samples,
)

from .base import BaseTransform, V2XTransform

__all__ = ["LSSTransform", 'LSSV2XTransform']


@VTRANSFORMS.register_module()
class LSSTransform(BaseTransform):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        image_size: Tuple[int, int],
        feature_size: Tuple[int, int],
        xbound: Tuple[float, float, float],
        ybound: Tuple[float, float, float],
        zbound: Tuple[float, float, float],
        dbound: Tuple[float, float, float],
        downsample: int = 1,
    ) -> None:
        super().__init__(
            in_channels=in_channels,
            out_channels=out_channels,
            image_size=image_size,
            feature_size=feature_size,
            xbound=xbound,
            ybound=ybound,
            zbound=zbound,
            dbound=dbound,
        )
        self.depthnet = nn.Conv2d(in_channels, self.D + self.C, 1)
        if downsample > 1:
            assert downsample == 2, downsample
            self.downsample = nn.Sequential(
                nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(True),
                nn.Conv2d(
                    out_channels,
                    out_channels,
                    3,
                    stride=downsample,
                    padding=1,
                    bias=False,
                ),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(True),
                nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(True),
            )
        else:
            self.downsample = nn.Identity()

    @force_fp32()
    def get_cam_feats(self, x):
        B, N, C, fH, fW = x.shape

        x = x.view(B * N, C, fH, fW)

        x = self.depthnet(x)
        depth = x[:, : self.D].softmax(dim=1)
        x = depth.unsqueeze(1) * x[:, self.D : (self.D + self.C)].unsqueeze(2)

        x = x.view(B, N, self.C, self.D, fH, fW)
        x = x.permute(0, 1, 3, 4, 5, 2)
        return x

    def forward(self, *args, **kwargs):
        x = super().forward(*args, **kwargs)
        x = self.downsample(x)
        return x
    
import torch
class no_jit_trace:
    def __enter__(self):
        # pylint: disable=protected-access
        self.state = torch._C._get_tracing_state()
        torch._C._set_tracing_state(None)

    def __exit__(self, *args):
        torch._C._set_tracing_state(self.state)
        self.state = None

@VTRANSFORMS.register_module()
class LSSV2XTransform(V2XTransform):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        image_size: Tuple[int, int],
        feature_size: Tuple[int, int],
        xbound: Tuple[float, float, float],
        ybound: Tuple[float, float, float],
        zbound: Tuple[float, float, float],
        dbound: Tuple[float, float, float],
        downsample: int = 1,
    ) -> None:
        super().__init__(
            in_channels=in_channels,
            out_channels=out_channels,
            image_size=image_size,
            feature_size=feature_size,
            xbound=xbound,
            ybound=ybound,
            zbound=zbound,
            dbound=dbound,
        )
        self.depthnet = nn.Conv2d(in_channels, self.D + self.C, 1)
        if downsample > 1:
            assert downsample == 2, downsample
            self.downsample = nn.Sequential(
                nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(True),
                nn.Conv2d(
                    out_channels,
                    out_channels,
                    3,
                    stride=downsample,
                    padding=1,
                    bias=False,
                ),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(True),
                nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(True),
            )
        else:
            self.downsample = nn.Identity()

    @force_fp32()
    def get_cam_feats(self, x, export=False, return_depth=False):
        if export:
            BN, C, fH, fW = map(int, x.shape)
            x = self.depthnet(x)
            depth = x[:, : self.D].softmax(dim=1)
            feat  = x[:, self.D : (self.D + self.C)]
            
            with no_jit_trace():
                x = depth.unsqueeze(1) * feat.unsqueeze(2)
                N = 1
                x = x.view(-1, N, self.C, self.D, fH, fW)
                x = x.permute(0, 1, 3, 4, 5, 2)
            return feat, depth, x
        else:
            B, N, C, fH, fW = x.shape
            x = x.view(B * N, C, fH, fW)
            x = self.depthnet(x)
            depth = x[:, : self.D].softmax(dim=1)
            x = depth.unsqueeze(1) * x[:, self.D : (self.D + self.C)].unsqueeze(2)

            x = x.view(B, N, self.C, self.D, fH, fW)
            x = x.permute(0, 1, 3, 4, 5, 2)
            if return_depth:
                depth = depth.view(B, N, self.D, fH, fW)
                return x, depth
            return x

    @force_fp32()
    def bev_pool_with_uncertainty(self, volume, depth, geometry):
        max_x = max(abs(float(self.xbound[0])), abs(float(self.xbound[1])))
        max_y = max(abs(float(self.ybound[0])), abs(float(self.ybound[1])))
        max_bev_range = (max_x ** 2 + max_y ** 2) ** 0.5
        weighted_uncertainty, probability_mass = (
            build_camera_uncertainty_samples(
                depth, geometry, max_bev_range=max_bev_range
            )
        )
        combined = torch.cat(
            (volume, weighted_uncertainty, probability_mass), dim=-1
        )
        pooled = self.bev_pool(geometry, combined)
        batch, _, height, width = pooled.shape
        height_bins = int(self.nx[2].item())
        channels_per_height = self.C + 3
        pooled = pooled.view(
            batch, height_bins, channels_per_height, height, width
        )
        camera_bev = pooled[:, :, : self.C].reshape(
            batch, height_bins * self.C, height, width
        )
        uncertainty_sum = pooled[:, :, self.C : self.C + 2].sum(dim=1)
        mass_sum = pooled[:, :, self.C + 2 : self.C + 3].sum(dim=1)
        observed = mass_sum > 1e-6
        uncertainty = uncertainty_sum / mass_sum.clamp_min(1e-6)
        uncertainty = torch.where(
            observed, uncertainty, torch.ones_like(uncertainty)
        )
        return camera_bev, uncertainty.clamp(0.0, 1.0)

    @force_fp32()
    def forward_with_uncertainty(
        self,
        img,
        points,
        camera2ego,
        lidar2ego,
        lidar2camera,
        lidar2image,
        camera_intrinsics,
        camera2lidar,
        img_aug_matrix,
        lidar_aug_matrix,
        metas,
        **kwargs,
    ):
        denorms = kwargs.get("denorms")
        if denorms is None:
            raise KeyError("denorms is required by LSSV2XTransform")
        geometry = self.get_geometry_rays(
            camera2lidar,
            camera_intrinsics,
            img_aug_matrix,
            lidar_aug_matrix,
            denorms,
        )
        volume, depth = self.get_cam_feats(img, return_depth=True)
        camera_bev, uncertainty = self.bev_pool_with_uncertainty(
            volume, depth, geometry
        )
        camera_bev = self.downsample(camera_bev)
        if tuple(uncertainty.shape[-2:]) != tuple(camera_bev.shape[-2:]):
            uncertainty = F.interpolate(
                uncertainty,
                size=camera_bev.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
        return camera_bev, uncertainty

    def forward(self, *args, **kwargs):
        x = super().forward(*args, **kwargs)
        x = self.downsample(x)
        return x
