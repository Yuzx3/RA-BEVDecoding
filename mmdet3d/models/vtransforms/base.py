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

import torch
from mmcv.runner import force_fp32
from torch import nn

from mmdet3d.ops import bev_pool

# import tensor
import numpy as np
import os
__all__ = ["BaseTransform", "BaseDepthTransform", "V2XTransform", "AdaptiveV2XTransform"]

class no_jit_trace:
    def __enter__(self):
        # pylint: disable=protected-access
        self.state = torch._C._get_tracing_state()
        torch._C._set_tracing_state(None)

    def __exit__(self, *args):
        torch._C._set_tracing_state(self.state)
        self.state = None

newx = None
class BEVPooling(torch.autograd.Function):
    @staticmethod
    def forward(ctx, feat, depth, intervals, geom_feats, num_intervals, C, H, W):
        return newx
    
    @staticmethod
    def symbolic(g, feat, depth, intervals, geom_feats, num_intervals, C, H, W):
        return g.op("BEVPooling", feat, depth, intervals, geom_feats, num_intervals, C_i=C, H_i=H, W_i=W)

def gen_dx_bx(xbound, ybound, zbound):
    dx = torch.Tensor([row[2] for row in [xbound, ybound, zbound]])
    bx = torch.Tensor([row[0] + row[2] / 2.0 for row in [xbound, ybound, zbound]])
    nx = torch.LongTensor(
        [(row[1] - row[0]) / row[2] for row in [xbound, ybound, zbound]]
    )
    return dx, bx, nx

class BaseTransform(nn.Module):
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
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.image_size = image_size
        self.feature_size = feature_size
        self.xbound = xbound
        self.ybound = ybound
        self.zbound = zbound
        self.dbound = dbound

        dx, bx, nx = gen_dx_bx(self.xbound, self.ybound, self.zbound)
        self.dx = nn.Parameter(dx, requires_grad=False)
        self.bx = nn.Parameter(bx, requires_grad=False)
        self.nx = nn.Parameter(nx, requires_grad=False)

        self.C = out_channels
        self.frustum = self.create_frustum()
        self.D = self.frustum.shape[0]
        self.fp16_enabled = False

    @force_fp32()
    def create_frustum(self):
        iH, iW = self.image_size
        fH, fW = self.feature_size

        ds = (
            torch.arange(*self.dbound, dtype=torch.float)
            .view(-1, 1, 1)
            .expand(-1, fH, fW)
        )
        D, _, _ = ds.shape

        xs = (
            torch.linspace(0, iW - 1, fW, dtype=torch.float)
            .view(1, 1, fW)
            .expand(D, fH, fW)
        )
        ys = (
            torch.linspace(0, iH - 1, fH, dtype=torch.float)
            .view(1, fH, 1)
            .expand(D, fH, fW)
        )

        frustum = torch.stack((xs, ys, ds), -1)
        return nn.Parameter(frustum, requires_grad=False)

    @force_fp32()
    def get_geometry(
        self,
        camera2lidar_rots,
        camera2lidar_trans,
        intrins,
        post_rots,
        post_trans,
        **kwargs,
    ):
        B, N, _ = camera2lidar_trans.shape

        # undo post-transformation
        # B x N x D x H x W x 3
        points = self.frustum - post_trans.view(B, N, 1, 1, 1, 3)
        points = (
            torch.inverse(post_rots)
            .view(B, N, 1, 1, 1, 3, 3)
            .matmul(points.unsqueeze(-1))
        )
        # cam_to_lidar
        points = torch.cat(
            (
                points[:, :, :, :, :, :2] * points[:, :, :, :, :, 2:3],
                points[:, :, :, :, :, 2:3],
            ),
            5,
        )
        combine = camera2lidar_rots.matmul(torch.inverse(intrins))
        points = combine.view(B, N, 1, 1, 1, 3, 3).matmul(points).squeeze(-1)
        points += camera2lidar_trans.view(B, N, 1, 1, 1, 3)

        if "extra_rots" in kwargs:
            extra_rots = kwargs["extra_rots"]
            points = (
                extra_rots.view(B, 1, 1, 1, 1, 3, 3)
                .repeat(1, N, 1, 1, 1, 1, 1)
                .matmul(points.unsqueeze(-1))
                .squeeze(-1)
            )
        if "extra_trans" in kwargs:
            extra_trans = kwargs["extra_trans"]
            points += extra_trans.view(B, 1, 1, 1, 1, 3).repeat(1, N, 1, 1, 1, 1)

        return points

    def get_cam_feats(self, x):
        raise NotImplementedError

    @force_fp32()
    def bev_pool(self, geom_feats, x):
        B, N, D, H, W, C = x.shape
        Nprime = B * N * D * H * W

        # flatten x
        x = x.reshape(Nprime, C)

        # flatten indices
        geom_feats = ((geom_feats - (self.bx - self.dx / 2.0)) / self.dx).long()
        geom_feats = geom_feats.view(Nprime, 3)
        batch_ix = torch.cat(
            [
                torch.full([Nprime // B, 1], ix, device=x.device, dtype=torch.long)
                for ix in range(B)
            ]
        )
        geom_feats = torch.cat((geom_feats, batch_ix), 1)

        # filter out points that are outside box
        kept = (
            (geom_feats[:, 0] >= 0)
            & (geom_feats[:, 0] < self.nx[0])
            & (geom_feats[:, 1] >= 0)
            & (geom_feats[:, 1] < self.nx[1])
            & (geom_feats[:, 2] >= 0)
            & (geom_feats[:, 2] < self.nx[2])
        )
        x = x[kept]
        geom_feats = geom_feats[kept]

        x = bev_pool(x, geom_feats, B, self.nx[2], self.nx[0], self.nx[1])

        # collapse Z
        final = torch.cat(x.unbind(dim=2), 1)

        return final

    @force_fp32()
    def forward(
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
        **kwargs,
    ):
        rots = camera2ego[..., :3, :3]
        trans = camera2ego[..., :3, 3]
        intrins = camera_intrinsics[..., :3, :3]
        post_rots = img_aug_matrix[..., :3, :3]
        post_trans = img_aug_matrix[..., :3, 3]
        lidar2ego_rots = lidar2ego[..., :3, :3]
        lidar2ego_trans = lidar2ego[..., :3, 3]
        camera2lidar_rots = camera2lidar[..., :3, :3]
        camera2lidar_trans = camera2lidar[..., :3, 3]

        extra_rots = lidar_aug_matrix[..., :3, :3]
        extra_trans = lidar_aug_matrix[..., :3, 3]

        geom = self.get_geometry(
            camera2lidar_rots,
            camera2lidar_trans,
            intrins,
            post_rots,
            post_trans,
            extra_rots=extra_rots,
            extra_trans=extra_trans,
        )

        x = self.get_cam_feats(img)
        x = self.bev_pool(geom, x)
        return x


class BaseDepthTransform(BaseTransform):
    @force_fp32()
    def forward(
        self,
        img,
        points,
        sensor2ego,
        lidar2ego,
        lidar2camera,
        lidar2image,
        cam_intrinsic,
        camera2lidar,
        img_aug_matrix,
        lidar_aug_matrix,
        metas,
        **kwargs,
    ):
        rots = sensor2ego[..., :3, :3]
        trans = sensor2ego[..., :3, 3]
        intrins = cam_intrinsic[..., :3, :3]
        post_rots = img_aug_matrix[..., :3, :3]
        post_trans = img_aug_matrix[..., :3, 3]
        lidar2ego_rots = lidar2ego[..., :3, :3]
        lidar2ego_trans = lidar2ego[..., :3, 3]
        camera2lidar_rots = camera2lidar[..., :3, :3]
        camera2lidar_trans = camera2lidar[..., :3, 3]

        batch_size = len(points)
        depth = torch.zeros(batch_size, img.shape[1], 1, *self.image_size).to(
            points[0].device
        )

        for b in range(batch_size):
            cur_coords = points[b][:, :3]
            cur_img_aug_matrix = img_aug_matrix[b]
            cur_lidar_aug_matrix = lidar_aug_matrix[b]
            cur_lidar2image = lidar2image[b]

            # inverse aug
            cur_coords -= cur_lidar_aug_matrix[:3, 3]
            cur_coords = torch.inverse(cur_lidar_aug_matrix[:3, :3]).matmul(
                cur_coords.transpose(1, 0)
            )
            # lidar2image
            cur_coords = cur_lidar2image[:, :3, :3].matmul(cur_coords)
            cur_coords += cur_lidar2image[:, :3, 3].reshape(-1, 3, 1)
            # get 2d coords
            dist = cur_coords[:, 2, :]
            cur_coords[:, 2, :] = torch.clamp(cur_coords[:, 2, :], 1e-5, 1e5)
            cur_coords[:, :2, :] /= cur_coords[:, 2:3, :]

            # imgaug
            cur_coords = cur_img_aug_matrix[:, :3, :3].matmul(cur_coords)
            cur_coords += cur_img_aug_matrix[:, :3, 3].reshape(-1, 3, 1)
            cur_coords = cur_coords[:, :2, :].transpose(1, 2)

            # normalize coords for grid sample
            cur_coords = cur_coords[..., [1, 0]]

            on_img = (
                (cur_coords[..., 0] < self.image_size[0])
                & (cur_coords[..., 0] >= 0)
                & (cur_coords[..., 1] < self.image_size[1])
                & (cur_coords[..., 1] >= 0)
            )
            for c in range(on_img.shape[0]):
                masked_coords = cur_coords[c, on_img[c]].long()
                masked_dist = dist[c, on_img[c]]
                depth[b, c, 0, masked_coords[:, 0], masked_coords[:, 1]] = masked_dist

        extra_rots = lidar_aug_matrix[..., :3, :3]
        extra_trans = lidar_aug_matrix[..., :3, 3]
        geom = self.get_geometry(
            camera2lidar_rots,
            camera2lidar_trans,
            intrins,
            post_rots,
            post_trans,
            extra_rots=extra_rots,
            extra_trans=extra_trans,
        )

        x = self.get_cam_feats(img, depth)
        x = self.bev_pool(geom, x)
        return x

class V2XTransform(nn.Module):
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
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.image_size = image_size
        self.feature_size = feature_size
        self.downsample_factor = int(image_size[0] / feature_size[0])
        self.xbound = xbound
        self.ybound = ybound
        self.zbound = zbound
        self.dbound = dbound

        dx, bx, nx = gen_dx_bx(self.xbound, self.ybound, self.zbound)
        self.dx = nn.Parameter(dx, requires_grad=False)
        self.bx = nn.Parameter(bx, requires_grad=False)
        self.nx = nn.Parameter(nx, requires_grad=False)

        self.C = out_channels
        self.fp16_enabled = False
        
        frustum, rays = self.create_frustum_rays()
        self.frustum_rays = frustum
        self.rays = rays
        self.D = self.frustum_rays.shape[0]
   
        
    def create_frustum_rays(self):
        """Generate frustum""" 
        ogfH, ogfW = self.image_size
        fH, fW = ogfH // self.downsample_factor, ogfW // self.downsample_factor
        
        Xs = torch.linspace(0, ogfW-1, fW)
        Ys = torch.linspace(0, ogfH-1, fH)
        Ys, Xs = torch.meshgrid(Ys, Xs)
        Zs = torch.ones_like(Xs)
        Ws = torch.ones_like(Xs)

        # H x W x 4
        rays = torch.stack([Xs, Ys, Zs, Ws], dim=-1).to(torch.float32)
        rays_d_bound = [0, 1, self.dbound[2]]

        # DID
        alpha = 1.5
        d_coords = torch.arange(rays_d_bound[2]) / rays_d_bound[2]
        d_coords = torch.pow(d_coords, alpha)        
        d_coords = rays_d_bound[0] + d_coords * (rays_d_bound[1] - rays_d_bound[0])
        d_coords = torch.tensor(d_coords, dtype=torch.float).view(-1, 1, 1).expand(-1, fH, fW)
        
        D, _, _ = d_coords.shape
        x_coords = torch.linspace(0, ogfW - 1, fW, dtype=torch.float).view(
            1, 1, fW).expand(D, fH, fW)
        y_coords = torch.linspace(0, ogfH - 1, fH,
                                dtype=torch.float).view(1, fH,
                                                        1).expand(D, fH, fW)
        paddings = torch.ones_like(d_coords)

        # D x H x W x 3
        frustum = torch.stack((x_coords, y_coords, d_coords, paddings), -1)
        return frustum, rays
        
    def get_geometry_rays(self, sensor2ego_mat, intrin_mat, ida_mat, bda_mat, denorms):
        """Transfer points from camera coord to ego coord.

        Args:
            rots(Tensor): Rotation matrix from camera to ego.
            trans(Tensor): Translation matrix from camera to ego.
            intrins(Tensor): Intrinsic matrix.
            post_rots_ida(Tensor): Rotation matrix for ida.
            post_trans_ida(Tensor): Translation matrix for ida
            post_rot_bda(Tensor): Rotation matrix for bda.

        Returns:
            Tensors: points ego coord.
        """
        batch_size, num_cams, _, _ = sensor2ego_mat.shape
        ego2sensor_mat = sensor2ego_mat.inverse()
        device = ego2sensor_mat.device

        H, W = self.rays.shape[:2]
        B, N = intrin_mat.shape[:2]
        O = (ego2sensor_mat @ torch.tensor([0, 0, 0, 1], dtype=torch.float32, device=device).view(1, 1, 4, 1))[..., :3, 0].view(B, N, 1, 1, 3, 1)
        n = (denorms[:, :, :3] / torch.norm(denorms[:, :, :3], dim=-1, keepdim=True)).view(B, N, 1, 1, 1, 3)
        P0 = O + self.dbound[0] * n.view(B, N, 1, 1, 3, 1)  
        P1 = O + self.dbound[1] * n.view(B, N, 1, 1, 3, 1)  
        self.rays = self.rays.to(intrin_mat.device)
        self.frustum_rays = self.frustum_rays.to(intrin_mat.device)
        
        rays = (self.rays.to(intrin_mat.device).view(1, 1, H, W, 4) @ (intrin_mat.inverse() @ ida_mat.inverse()).permute(0, 1, 3, 2).reshape(B, N, 1, 4, 4))[..., :3]
        dirs = (rays / torch.norm(rays, dim=-1, keepdim=True)).unsqueeze(-1)

        t0 = (n @ P0) / (n @ dirs)
        t1 = (n @ P1) / (n @ dirs)

        D, H, W, _ = self.frustum_rays.shape
        gap  = t0 - t1
        points = self.frustum_rays.view(1, 1, D, H, W, 4).repeat(B, N, 1, 1, 1, 1)
        points[..., 2] = (t0.view(B, N, 1, H, W) - points[..., 2] * gap.view(B, N, 1, H, W)) * dirs[..., 2, 0].view(B, N, 1, H, W)
        points = points @ ida_mat.inverse().permute(0, 1, 3, 2).reshape(B, N, 1, 1, 4, 4)
        points[..., :2] *= points[..., [2]]

        matrix = sensor2ego_mat @ intrin_mat.inverse()
        if bda_mat is not None:
            matrix = bda_mat.unsqueeze(1) @ matrix

        return (points @ matrix.permute(0, 1, 3, 2).reshape(B, N, 1, 1, 4, 4))[..., :3]

    def get_cam_feats(self, x):
        raise NotImplementedError

    @force_fp32()
    def bev_pool(self, geom_feats, x, export = False):
        B, N, D, H, W, C = x.shape
        Nprime = B * N * D * H * W

        # flatten x
        x = x.reshape(Nprime, C)

        # flatten indices
        geom_feats = ((geom_feats - (self.bx - self.dx / 2.0)) / self.dx).long()
        geom_feats = geom_feats.view(Nprime, 3)
        batch_ix = torch.cat(
            [
                torch.full([Nprime // B, 1], ix, device=x.device, dtype=torch.long)
                for ix in range(B)
            ]
        )
        if export:
            geom_feats = torch.cat((geom_feats, batch_ix, torch.arange(len(batch_ix), device=batch_ix.device, dtype=torch.int32).unsqueeze(1)), 1)
        else:
            geom_feats = torch.cat((geom_feats, batch_ix), 1)

        # filter out points that are outside box
        kept = (
            (geom_feats[:, 0] >= 0)
            & (geom_feats[:, 0] < self.nx[0])
            & (geom_feats[:, 1] >= 0)
            & (geom_feats[:, 1] < self.nx[1])
            & (geom_feats[:, 2] >= 0)
            & (geom_feats[:, 2] < self.nx[2])
        )
        x = x[kept]
        geom_feats = geom_feats[kept]
        if export:
            x, intervals, geom_feats = bev_pool(x, geom_feats, B, self.nx[2], self.nx[0], self.nx[1], export = True)
        else:
            x = bev_pool(x, geom_feats, B, self.nx[2], self.nx[0], self.nx[1])
        # collapse Z
        final = torch.cat(x.unbind(dim=2), 1)

        if export:
            return final, intervals, geom_feats
        else:
            return final

    @force_fp32()
    def forward(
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
        if 'denorms' in kwargs.keys():
            denorms = kwargs['denorms']

        geom = self.get_geometry_rays(
            camera2lidar,
            camera_intrinsics,
            img_aug_matrix,
            lidar_aug_matrix,
            denorms
        )
        x = self.get_cam_feats(img)
        x = self.bev_pool(geom, x)
        return x
    
    # @force_fp32()
    def export(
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
        intervals,
        geometry,
        num_intervals,
        **kwargs,
    ):
        if 'denorms' in kwargs.keys():
            denorms = kwargs['denorms']

        feat, depth, x = self.get_cam_feats(img, export=True)
        torch.save([
            camera2lidar,
            camera_intrinsics,
            img_aug_matrix,
            lidar_aug_matrix,
            denorms
        ], "metas.pth")
        
        with no_jit_trace():
            camera2lidar, camera_intrinsics, img_aug_matrix, lidar_aug_matrix, denorms = torch.load("metas.pth")
            if os.path.exists('metas.pth'): 
                os.remove('metas.pth')
                
            geom = self.get_geometry_rays(
                camera2lidar,
                camera_intrinsics,
                img_aug_matrix,
                lidar_aug_matrix,
                denorms
            )
            x, local_intervals, local_geom_feats = self.bev_pool(geom, x ,export= True)
            global newx
            newx = x

        return BEVPooling.apply(feat.permute(0, 2, 3, 1), depth, intervals, geometry, num_intervals, int(x.size(1)), int(x.size(2)), int(x.size(3)))

# ---------------------------------------------------------------------------
# B1) Scene-content-adaptive variable-granularity voxel grid representation.
#
# `AdaptiveV2XTransform` is an additive, opt-in counterpart to `V2XTransform`
# above. It does not modify any existing class/behavior; it is only used when
# a config explicitly selects an adaptive vtransform type (e.g.
# `LSSV2XAdaptiveTransform` in lss.py). See granularity.py for the two
# mechanisms it wires in:
#   - image-plane adaptive step size, via a joint (texture+semantic) entropy
#     map that content-adaptively warps where the frustum samples the image
#     plane (denser sampling in high-information regions);
#   - depth-direction adaptive step size, via a per-pixel "depth significance"
#     score (a stand-in for the unavailable "research content A" depth
#     discontinuity/saliency estimator) that reshapes the DID power-law
#     exponent per pixel instead of using one fixed global exponent.
# ---------------------------------------------------------------------------
from .granularity import AdaptiveGranularityModule


class AdaptiveV2XTransform(nn.Module):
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
        granularity_cfg: dict = None,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.image_size = image_size
        self.feature_size = feature_size
        self.downsample_factor = int(image_size[0] / feature_size[0])
        self.xbound = xbound
        self.ybound = ybound
        self.zbound = zbound
        self.dbound = dbound

        dx, bx, nx = gen_dx_bx(self.xbound, self.ybound, self.zbound)
        self.dx = nn.Parameter(dx, requires_grad=False)
        self.bx = nn.Parameter(bx, requires_grad=False)
        self.nx = nn.Parameter(nx, requires_grad=False)

        self.C = out_channels
        self.D = int(self.dbound[2])
        self.fp16_enabled = False

        granularity_cfg = granularity_cfg or {}
        self.granularity = AdaptiveGranularityModule(
            in_channels=in_channels, **granularity_cfg
        )

    def get_cam_feats(self, x):
        raise NotImplementedError

    @force_fp32()
    def get_geometry_rays_adaptive(
        self,
        sensor2ego_mat,
        intrin_mat,
        ida_mat,
        bda_mat,
        denorms,
        grid_x,
        grid_y,
        alpha_map,
    ):
        """Adaptive counterpart of V2XTransform.get_geometry_rays.

        grid_x, grid_y: (B, N, H, W) sampled pixel coordinates (in full-image
            pixel units, same convention as the uniform Xs/Ys used by the
            baseline) for every frustum column.
        alpha_map: (B, N, H, W) per-pixel DID power-law exponent controlling
            the depth-direction step size.
        Returns: (B, N, D, H, W, 3) points in ego/lidar coordinates.
        """
        B, N = intrin_mat.shape[:2]
        H, W = grid_x.shape[-2:]
        D = self.D
        device = intrin_mat.device

        ego2sensor_mat = sensor2ego_mat.inverse()
        O = ego2sensor_mat[..., :3, 3]  # (B, N, 3)
        n_vec = denorms[..., :3] / torch.norm(denorms[..., :3], dim=-1, keepdim=True)

        P0 = O + self.dbound[0] * n_vec  # (B, N, 3)
        P1 = O + self.dbound[1] * n_vec  # (B, N, 3)
        n_dot_P0 = (n_vec * P0).sum(-1)  # (B, N)
        n_dot_P1 = (n_vec * P1).sum(-1)  # (B, N)

        ones_hw = torch.ones_like(grid_x)
        rays_grid = torch.stack([grid_x, grid_y, ones_hw, ones_hw], dim=-1)  # (B,N,H,W,4)

        M = (intrin_mat.inverse() @ ida_mat.inverse()).permute(0, 1, 3, 2)  # (B,N,4,4)
        rays_cam = torch.matmul(
            rays_grid.unsqueeze(-2), M.view(B, N, 1, 1, 4, 4)
        ).squeeze(-2)[..., :3]  # (B, N, H, W, 3)
        dirs = torch.nn.functional.normalize(rays_cam, dim=-1)  # (B, N, H, W, 3)

        n_dot_dir = (n_vec.view(B, N, 1, 1, 3) * dirs).sum(-1)  # (B, N, H, W)
        # Guard against rays (nearly) parallel to the ground plane: dividing by
        # a near-zero n_dot_dir would blow up t0/t1 to +-inf, and casting
        # inf/nan to a long voxel index further down is undefined behavior --
        # it can silently produce an in-range garbage index instead of being
        # filtered out by the bounds check, which corrupts the custom CUDA
        # bev_pool kernel's memory access and manifests later as an unrelated
        # "CUDA error: device-side assert triggered" / process abort. Clamp
        # the denominator's magnitude away from zero (keeping its sign) so
        # this degenerates to a large-but-finite, safely-filterable value.
        eps = 1e-4
        n_dot_dir_sign = torch.where(
            n_dot_dir >= 0, torch.ones_like(n_dot_dir), -torch.ones_like(n_dot_dir)
        )
        n_dot_dir_safe = n_dot_dir_sign * n_dot_dir.abs().clamp_min(eps)

        t0 = n_dot_P0.view(B, N, 1, 1) / n_dot_dir_safe  # (B, N, H, W)
        t1 = n_dot_P1.view(B, N, 1, 1) / n_dot_dir_safe  # (B, N, H, W)
        gap = t0 - t1
        dirs_z = dirs[..., 2]  # (B, N, H, W)

        d_idx = (torch.arange(D, device=device, dtype=torch.float32) / D).view(
            1, 1, D, 1, 1
        )
        alpha = alpha_map.view(B, N, 1, H, W)
        d_norm = torch.pow(d_idx, alpha)  # (B, N, D, H, W)

        z_cam = (
            t0.view(B, N, 1, H, W) - d_norm * gap.view(B, N, 1, H, W)
        ) * dirs_z.view(B, N, 1, H, W)

        x_coord = grid_x.view(B, N, 1, H, W).expand(B, N, D, H, W)
        y_coord = grid_y.view(B, N, 1, H, W).expand(B, N, D, H, W)
        ones_full = torch.ones_like(z_cam)

        points = torch.stack([x_coord, y_coord, z_cam, ones_full], dim=-1)  # (B,N,D,H,W,4)

        ida_inv = ida_mat.inverse().permute(0, 1, 3, 2).view(B, N, 1, 1, 1, 4, 4)
        points = torch.matmul(points.unsqueeze(-2), ida_inv).squeeze(-2)
        xy = points[..., :2] * points[..., 2:3]
        points = torch.cat([xy, points[..., 2:]], dim=-1)

        matrix = sensor2ego_mat @ intrin_mat.inverse()
        if bda_mat is not None:
            matrix = bda_mat.unsqueeze(1) @ matrix
        matrix = matrix.permute(0, 1, 3, 2).view(B, N, 1, 1, 1, 4, 4)
        points = torch.matmul(points.unsqueeze(-2), matrix).squeeze(-2)[..., :3]
        # Final safety net: replace any remaining NaN/Inf (e.g. from other
        # degenerate camera geometries not fully covered by the n_dot_dir
        # guard above) with a large finite sentinel. This keeps the value on
        # a well-defined float -> long path so it lands far outside the BEV
        # grid and gets dropped by bev_pool's bounds-check mask, instead of
        # risking an out-of-bounds / illegal CUDA memory access.
        points = torch.nan_to_num(points, nan=1e6, posinf=1e6, neginf=-1e6)
        return points

    @force_fp32()
    def bev_pool(self, geom_feats, x):
        B, N, D, H, W, C = x.shape
        Nprime = B * N * D * H * W

        x = x.reshape(Nprime, C)

        geom_feats = ((geom_feats - (self.bx - self.dx / 2.0)) / self.dx).long()
        geom_feats = geom_feats.view(Nprime, 3)
        batch_ix = torch.cat(
            [
                torch.full([Nprime // B, 1], ix, device=x.device, dtype=torch.long)
                for ix in range(B)
            ]
        )
        geom_feats = torch.cat((geom_feats, batch_ix), 1)

        kept = (
            (geom_feats[:, 0] >= 0)
            & (geom_feats[:, 0] < self.nx[0])
            & (geom_feats[:, 1] >= 0)
            & (geom_feats[:, 1] < self.nx[1])
            & (geom_feats[:, 2] >= 0)
            & (geom_feats[:, 2] < self.nx[2])
        )
        x = x[kept]
        geom_feats = geom_feats[kept]

        x = bev_pool(x, geom_feats, B, self.nx[2], self.nx[0], self.nx[1])

        final = torch.cat(x.unbind(dim=2), 1)
        return final

    @force_fp32()
    def forward(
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
        denorms = kwargs.get("denorms", None)
        if denorms is None:
            raise ValueError(
                "AdaptiveV2XTransform requires `denorms` (ground-plane normal per "
                "camera), same as the baseline V2XTransform/LSSV2XTransform."
            )

        x, grid_x, grid_y, alpha_map = self.get_cam_feats(img)
        geom = self.get_geometry_rays_adaptive(
            camera2lidar,
            camera_intrinsics,
            img_aug_matrix,
            lidar_aug_matrix,
            denorms,
            grid_x,
            grid_y,
            alpha_map,
        )
        x = self.bev_pool(geom, x)
        return x


# ---------------------------------------------------------------------------
# B3) Efficient feature filling for the elastic-granularity sparse voxel
# structure (depth-consistency weighted back-projection).
#
# Goal from the proposal: B1's adaptive depth sampling is "near-dense,
# far-sparse" along each camera ray (finer steps close to the camera, coarser
# steps far away). In this forward-splat (LSS-style) pipeline that sparsity
# shows up as some far-range BEV cells receiving weak or no support from any
# ray sample, and as potential aliasing when two rays' samples land close to
# a cell boundary.
#
# The proposal's formulas (5)/(6) describe this in a voxel-queries-image
# (backward, deformable-attention-style) formulation. This codebase's
# LSSV2X*Transform family is a forward-splat (image-to-voxel) pipeline, so we
# adapt the same underlying idea -- weighting a sample's contribution by how
# consistent its true geometric position is with the discrete grid it lands
# in -- to the place where the near-dense/far-sparse gaps actually occur here:
# the (X, Y) BEV plane (Z is collapsed to a single cell in this BEV
# representation -- see zbound in the configs -- so it is kept as a hard
# assignment exactly like the baseline; splitting it bilinearly would silently
# discard half the energy at the single valid Z index).
#
# BilinearBEVSplatMixin overrides only `bev_pool`: instead of flooring each
# point's continuous (X, Y) grid position to a single cell, it splats the
# point across its 4 neighboring cells with standard bilinear weights. Each
# far-range sample now contributes to up to 4 cells instead of 1, which both
# fills the sparse-far-range gaps and reduces boundary aliasing. It is a
# mixin so it can be combined with any existing *V2XTransform class via
# multiple inheritance without touching that class's code.
# ---------------------------------------------------------------------------
class BilinearBEVSplatMixin:
    @force_fp32()
    def bev_pool(self, geom_feats, x):
        B, N, D, H, W, C = x.shape
        Nprime = B * N * D * H * W
        x = x.reshape(Nprime, C)

        # continuous (float) grid coordinates -- NOT floored yet, unlike the
        # baseline bev_pool implementations.
        geom_f = (geom_feats - (self.bx - self.dx / 2.0)) / self.dx
        geom_f = geom_f.view(Nprime, 3)

        batch_ix = torch.cat(
            [
                torch.full([Nprime // B, 1], ix, device=x.device, dtype=torch.long)
                for ix in range(B)
            ]
        )

        x_floor = torch.floor(geom_f[:, 0])
        y_floor = torch.floor(geom_f[:, 1])
        z_idx = geom_f[:, 2].long()  # Z: hard assignment, see class docstring above

        wx = (geom_f[:, 0] - x_floor).clamp(0.0, 1.0)
        wy = (geom_f[:, 1] - y_floor).clamp(0.0, 1.0)

        corners = (
            (x_floor, y_floor, (1 - wx) * (1 - wy)),
            (x_floor, y_floor + 1, (1 - wx) * wy),
            (x_floor + 1, y_floor, wx * (1 - wy)),
            (x_floor + 1, y_floor + 1, wx * wy),
        )

        final = None
        for cx, cy, w in corners:
            idx = torch.stack([cx.long(), cy.long(), z_idx], dim=1)
            idx = torch.cat([idx, batch_ix], dim=1)

            kept = (
                (idx[:, 0] >= 0)
                & (idx[:, 0] < self.nx[0])
                & (idx[:, 1] >= 0)
                & (idx[:, 1] < self.nx[1])
                & (idx[:, 2] >= 0)
                & (idx[:, 2] < self.nx[2])
                & (w > 0)
            )
            if not torch.any(kept):
                continue
            x_c = x[kept] * w[kept].unsqueeze(-1)
            idx_c = idx[kept]

            pooled = bev_pool(x_c, idx_c, B, self.nx[2], self.nx[0], self.nx[1])
            final_c = torch.cat(pooled.unbind(dim=2), 1)
            final = final_c if final is None else final + final_c

        if final is None:
            final = x.new_zeros(B, C * int(self.nx[2]), int(self.nx[0]), int(self.nx[1]))
        return final
