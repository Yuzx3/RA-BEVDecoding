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

from typing import Any, Dict

import torch
from mmcv.runner import auto_fp16, force_fp32
from torch import nn
from torch.nn import functional as F

from mmdet3d.models.builder import (
    build_backbone,
    build_fuser,
    build_head,
    build_neck,
    build_vtransform,
)
from mmdet3d.ops import Voxelization, DynamicScatter
from mmdet3d.models import FUSIONMODELS
from mmdet3d.models.roadside_uncertainty import LidarPillarUncertainty


from .adaptive_bev import GeometryGuidedBudgetBEV
from .base import Base3DFusionModel
from .roadside_utility_targets import (
    box_coverage_loss,
    build_roadside_tile_targets,
    center_coverage_loss,
    quality_focal_binary_loss,
    selected_box_recall,
    selected_center_recall,
)

__all__ = ["BEVFusion"]


@FUSIONMODELS.register_module()
class BEVFusion(Base3DFusionModel):
    def __init__(
        self,
        encoders: Dict[str, Any],
        fuser: Dict[str, Any],
        decoder: Dict[str, Any],
        heads: Dict[str, Any],
        adaptive_bev: Dict[str, Any] = None,
        roadside_uncertainty: Dict[str, Any] = None,
        **kwargs,
    ) -> None:
        super().__init__()

        self.encoders = nn.ModuleDict()
        if encoders.get("camera") is not None:
            self.encoders["camera"] = nn.ModuleDict(
                {
                    "backbone": build_backbone(encoders["camera"]["backbone"]),
                    "neck": build_neck(encoders["camera"]["neck"]),
                    "vtransform": build_vtransform(encoders["camera"]["vtransform"]),
                }
            )
        if encoders.get("lidar") is not None:
            if encoders["lidar"]["voxelize"].get("max_num_points", -1) > 0:
                voxelize_module = Voxelization(**encoders["lidar"]["voxelize"])
            else:
                voxelize_module = DynamicScatter(**encoders["lidar"]["voxelize"])
            self.encoders["lidar"] = nn.ModuleDict(
                {
                    "voxelize": voxelize_module,
                    "backbone": build_backbone(encoders["lidar"]["backbone"]),
                }
            )
            self.voxelize_reduce = encoders["lidar"].get("voxelize_reduce", True)

        if fuser is not None:
            self.fuser = build_fuser(fuser)
        else:
            self.fuser = None

        uncertainty_cfg = dict(roadside_uncertainty or {})
        self.roadside_uncertainty_enabled = bool(
            uncertainty_cfg.pop("enabled", False)
        )
        self.roadside_uncertainty_channels = 0
        self.lidar_uncertainty = None
        if self.roadside_uncertainty_enabled:
            if "camera" in self.encoders:
                self.roadside_uncertainty_channels += 2
            if "lidar" in self.encoders:
                lidar_cfg = encoders["lidar"]
                middle_cfg = lidar_cfg["backbone"]["pts_middle_encoder"]
                voxel_cfg = lidar_cfg["voxelize"]
                self.lidar_uncertainty = LidarPillarUncertainty(
                    output_shape=middle_cfg["output_shape"],
                    voxel_size=voxel_cfg["voxel_size"],
                    max_num_points=voxel_cfg["max_num_points"],
                    **uncertainty_cfg,
                )
                self.roadside_uncertainty_channels += 2

        adaptive_cfg = dict(adaptive_bev or {})
        adaptive_enabled = adaptive_cfg.pop("enabled", False)
        self.adaptive_replaces_decoder = bool(
            adaptive_enabled and adaptive_cfg.pop("replace_decoder", True)
        )
        self.adaptive_utility_loss_weight = float(
            adaptive_cfg.pop("utility_loss_weight", 1.0)
        )
        self.adaptive_auto_utility_target = bool(
            adaptive_cfg.pop("auto_utility_target", False)
        )
        self.adaptive_utility_focal_gamma = float(
            adaptive_cfg.pop("utility_focal_gamma", 2.0)
        )
        self.adaptive_utility_positive_weight = float(
            adaptive_cfg.pop("utility_positive_weight", 2.0)
        )
        self.adaptive_coverage_loss_weight = float(
            adaptive_cfg.pop("coverage_loss_weight", 0.5)
        )
        self.adaptive_box_coverage_loss_weight = float(
            adaptive_cfg.pop("box_coverage_loss_weight", 0.0)
        )
        self.adaptive_box_use_edge_midpoints = bool(
            adaptive_cfg.pop("box_use_edge_midpoints", True)
        )
        self.adaptive_box_corner_weight = float(
            adaptive_cfg.pop("box_corner_weight", 1.0)
        )
        self.adaptive_box_edge_weight = float(
            adaptive_cfg.pop("box_edge_weight", 0.5)
        )
        self.adaptive_box_boundary_dilation = int(
            adaptive_cfg.pop("box_boundary_dilation", 0)
        )
        self.adaptive_target_base_sigma = float(
            adaptive_cfg.pop("target_base_sigma", 0.75)
        )
        self.adaptive_target_distance_weight = float(
            adaptive_cfg.pop("target_distance_weight", 0.20)
        )
        self.adaptive_target_uncertainty_weight = float(
            adaptive_cfg.pop("target_uncertainty_weight", 0.15)
        )
        self.adaptive_target_class_weights = adaptive_cfg.pop(
            "target_class_weights", None
        )
        self.adaptive_target_xbound = tuple(
            adaptive_cfg.get("xbound", (0.0, 102.4, 0.8))
        )
        self.adaptive_target_ybound = tuple(
            adaptive_cfg.get("ybound", (-51.2, 51.2, 0.8))
        )
        if adaptive_enabled:
            adaptive_cfg.setdefault(
                "uncertainty_channels", self.roadside_uncertainty_channels
            )
            adaptive_cfg.setdefault(
                "in_channels", decoder["backbone"]["in_channels"]
            )
            adaptive_cfg.setdefault(
                "out_channels",
                decoder["neck"].get(
                    "out_channels", adaptive_cfg["in_channels"]
                ),
            )
            if not self.adaptive_replaces_decoder:
                adaptive_cfg["out_channels"] = adaptive_cfg["in_channels"]
            self.adaptive_bev = GeometryGuidedBudgetBEV(**adaptive_cfg)
        else:
            self.adaptive_bev = None

        if self.adaptive_replaces_decoder:
            self.decoder = nn.ModuleDict()
        else:
            self.decoder = nn.ModuleDict(
                {
                    "backbone": build_backbone(decoder["backbone"]),
                    "neck": build_neck(decoder["neck"]),
                }
            )
        self.heads = nn.ModuleDict()
        for name in heads:
            if heads[name] is not None:
                self.heads[name] = build_head(heads[name])

        if "loss_scale" in kwargs:
            self.loss_scale = kwargs["loss_scale"]
        else:
            self.loss_scale = dict()
            for name in heads:
                if heads[name] is not None:
                    self.loss_scale[name] = 1.0

        self.init_weights()

    @staticmethod
    def _align_bev_tensors(tensors, target_size=None):
        """Align a collection of BEV tensors to one spatial resolution.

        Args:
            tensors: Sequence of tensors shaped [B, C, H, W].
            target_size: Optional (height, width). When omitted, the largest
                height and width present in the tensors are used.

        Returns:
            A tuple containing the aligned tensor list and target size.
        """
        if not tensors:
            return [], target_size

        for index, tensor in enumerate(tensors):
            if not isinstance(tensor, torch.Tensor):
                raise TypeError(
                    "BEV item {} must be a tensor, got {}".format(
                        index, type(tensor).__name__
                    )
                )
            if tensor.dim() != 4:
                raise ValueError(
                    "BEV item {} must have shape [B, C, H, W], got {}".format(
                        index, tuple(tensor.shape)
                    )
                )

        if target_size is None:
            target_size = (
                max(int(tensor.shape[-2]) for tensor in tensors),
                max(int(tensor.shape[-1]) for tensor in tensors),
            )
        else:
            target_size = (int(target_size[0]), int(target_size[1]))

        aligned = []
        for tensor in tensors:
            if tuple(tensor.shape[-2:]) != target_size:
                tensor = F.interpolate(
                    tensor,
                    size=target_size,
                    mode="bilinear",
                    align_corners=False,
                )
            aligned.append(tensor)

        return aligned, target_size

    def init_weights(self) -> None:
        if "camera" in self.encoders:
            self.encoders["camera"]["backbone"].init_weights()

    def extract_camera_features(
        self,
        x,
        points,
        camera2ego,
        lidar2ego,
        lidar2camera,
        lidar2image,
        camera_intrinsics,
        camera2lidar,
        img_aug_matrix,
        lidar_aug_matrix,
        img_metas,
        return_uncertainty=False,
        **kwargs
    ) -> torch.Tensor:
        B, N, C, H, W = x.size()
        x = x.view(B * N, C, H, W)

        x = self.encoders["camera"]["backbone"](x)
        x = self.encoders["camera"]["neck"](x)

        if not isinstance(x, torch.Tensor):
            if 'denorms' in kwargs.keys():
                x = x[1]
            else:
                x = x[0]
                
        BN, C, H, W = x.size()
        x = x.view(B, int(BN / B), C, H, W)

        vtransform = self.encoders["camera"]["vtransform"]
        transform_args = (
            x,
            points,
            camera2ego,
            lidar2ego,
            lidar2camera,
            lidar2image,
            camera_intrinsics,
            camera2lidar,
            img_aug_matrix,
            lidar_aug_matrix,
            img_metas,
        )
        if return_uncertainty and hasattr(
            vtransform, "forward_with_uncertainty"
        ):
            return vtransform.forward_with_uncertainty(
                *transform_args, **kwargs
            )
        x = vtransform(*transform_args, **kwargs)
        return x

    def extract_lidar_features(
        self, x, return_uncertainty=False
    ) -> torch.Tensor:
        feats, coords, sizes = self.voxelize(x)
        batch_size = len(x)
        uncertainty = None
        if return_uncertainty and self.lidar_uncertainty is not None:
            uncertainty = self.lidar_uncertainty(
                feats, sizes, coords, batch_size
            )
        x = self.encoders["lidar"]["backbone"](
            feats, coords, batch_size, sizes=sizes
        )
        if return_uncertainty:
            return x, uncertainty
        return x

    @torch.no_grad()
    @force_fp32()
    def voxelize(self, points):
        feats, coords, sizes = [], [], []
        for k, res in enumerate(points):
            ret = self.encoders["lidar"]["voxelize"](res)
            if len(ret) == 3:
                # hard voxelize
                f, c, n = ret
            else:
                assert len(ret) == 2
                f, c = ret
                n = None
            feats.append(f)
            coords.append(F.pad(c, (1, 0), mode="constant", value=k))
            if n is not None:
                sizes.append(n)

        feats = torch.cat(feats, dim=0)
        coords = torch.cat(coords, dim=0)
        if len(sizes) > 0:
            sizes = torch.cat(sizes, dim=0)
            if self.voxelize_reduce:
                feats = feats.sum(dim=1, keepdim=False) / sizes.type_as(feats).view(
                    -1, 1
                )
                feats = feats.contiguous()

        return feats, coords, sizes

    @auto_fp16(apply_to=("img", "points"))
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
        gt_masks_bev=None,
        gt_bboxes_3d=None,
        gt_labels_3d=None,
        **kwargs,
    ):
        if isinstance(img, list):
            raise NotImplementedError
        else:
            outputs = self.forward_single(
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
                gt_masks_bev,
                gt_bboxes_3d,
                gt_labels_3d,
                **kwargs,
            )
            return outputs

    @auto_fp16(apply_to=("img", "points"))
    def forward_single(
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
        gt_masks_bev=None,
        gt_bboxes_3d=None,
        gt_labels_3d=None,
        **kwargs,
    ):
        features = []
        uncertainties = []
        need_uncertainty = bool(
            self.adaptive_bev is not None
            and getattr(self, "roadside_uncertainty_enabled", False)
            and getattr(self.adaptive_bev, "uncertainty_channels", 0) > 0
        )
        for sensor in (
            self.encoders if self.training else list(self.encoders.keys())[::-1]
        ):
            if sensor == "camera":
                feature = self.extract_camera_features(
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
                    return_uncertainty=need_uncertainty,
                    **kwargs
                )
            elif sensor == "lidar":
                feature = self.extract_lidar_features(
                    points, return_uncertainty=need_uncertainty
                )
            else:
                raise ValueError(f"unsupported sensor: {sensor}")
            if need_uncertainty:
                feature, sensor_uncertainty = feature
                if sensor_uncertainty is None:
                    raise RuntimeError(
                        "roadside uncertainty is unavailable for {}".format(sensor)
                    )
                uncertainties.append(sensor_uncertainty)
            features.append(feature)

        if not self.training:
            # avoid OOM
            features = features[::-1]
            uncertainties = uncertainties[::-1]

        # Camera and LiDAR encoders may produce different BEV resolutions
        # (for example 128x128 and 256x256 in the 0.4 m configuration).
        # Align both the main features and auxiliary uncertainty maps before
        # fusion so every downstream component operates on the same grid.
        # Match the declared decoder lattice, not the largest encoder grid.
        # RCooper: 0.5 m pillars (400x400) -> 1.0 m fused BEV (200x200).
        # DAIR: both encoders and the decoder already use 128x128.
        target_size = (
            self.adaptive_bev.bev_shape
            if self.adaptive_bev is not None else None
        )
        features, fusion_target_size = self._align_bev_tensors(
            features, target_size=target_size
        )
        if uncertainties:
            uncertainties, _ = self._align_bev_tensors(
                uncertainties,
                target_size=fusion_target_size,
            )

        if self.fuser is not None:
            x = self.fuser(features)
        else:
            assert len(features) == 1, features
            x = features[0]

        batch_size = x.shape[0]

        adaptive_aux = None
        if self.adaptive_bev is not None:
            uncertainty = None
            if uncertainties:
                uncertainty = torch.cat(uncertainties, dim=1)
            x, adaptive_aux = self.adaptive_bev(
                x, uncertainty=uncertainty
            )

        if not self.adaptive_replaces_decoder:
            x = self.decoder["backbone"](x)
            x = self.decoder["neck"](x)

        if self.training:
            outputs = {}
            if adaptive_aux is not None:
                outputs["stats/adaptive/selected_tiles"] = adaptive_aux[
                    "current_topk"
                ].detach()
                outputs["stats/adaptive/temperature"] = adaptive_aux[
                    "current_temperature"
                ].detach()
                outputs["stats/adaptive/halo_size"] = adaptive_aux[
                    "halo_size"
                ].detach()
                outputs["stats/adaptive/fine_patch_size"] = adaptive_aux[
                    "fine_patch_size"
                ].detach()
                outputs["stats/adaptive/selection_entropy"] = adaptive_aux[
                    "selection_entropy"
                ].detach()
                if "uncertainty_mean" in adaptive_aux:
                    outputs["stats/adaptive/uncertainty_mean"] = adaptive_aux[
                        "uncertainty_mean"
                    ].detach()
                utility_target = kwargs.get("adaptive_utility_target")
                center_target = None
                box_target = kwargs.get("adaptive_box_target")
                if (
                    utility_target is None
                    and self.adaptive_auto_utility_target
                    and gt_bboxes_3d is not None
                    and gt_labels_3d is not None
                ):
                    target_result = build_roadside_tile_targets(
                        gt_bboxes_3d=gt_bboxes_3d,
                        gt_labels_3d=gt_labels_3d,
                        tile_grid=self.adaptive_bev.tile_grid,
                        xbound=self.adaptive_target_xbound,
                        ybound=self.adaptive_target_ybound,
                        uncertainty=uncertainty,
                        class_weights=self.adaptive_target_class_weights,
                        base_sigma=self.adaptive_target_base_sigma,
                        distance_weight=self.adaptive_target_distance_weight,
                        uncertainty_weight=self.adaptive_target_uncertainty_weight,
                        reference_tensor=adaptive_aux["utility_logits"],
                        return_box_target=(
                            self.adaptive_box_coverage_loss_weight > 0
                        ),
                        box_use_edge_midpoints=(
                            self.adaptive_box_use_edge_midpoints
                        ),
                        box_corner_weight=self.adaptive_box_corner_weight,
                        box_edge_weight=self.adaptive_box_edge_weight,
                        box_boundary_dilation=(
                            self.adaptive_box_boundary_dilation
                        ),
                    )
                    utility_target, center_target = target_result[:2]
                    if len(target_result) > 2:
                        box_target = target_result[2]
                if utility_target is not None:
                    target = utility_target.to(
                        device=adaptive_aux["utility_logits"].device,
                        dtype=adaptive_aux["utility_logits"].dtype,
                    ).flatten(1)
                    if target.shape != adaptive_aux["utility_logits"].shape:
                        raise ValueError(
                            "adaptive_utility_target must have one value per tile"
                        )
                    outputs["loss/adaptive/utility"] = quality_focal_binary_loss(
                        adaptive_aux["utility_logits"],
                        target,
                        gamma=self.adaptive_utility_focal_gamma,
                        positive_weight=self.adaptive_utility_positive_weight,
                    ) * self.adaptive_utility_loss_weight
                    outputs["stats/adaptive/utility_target_mean"] = (
                        target.mean().detach()
                    )
                    if center_target is not None:
                        center_target = center_target.to(
                            device=adaptive_aux["utility_logits"].device,
                            dtype=adaptive_aux["utility_logits"].dtype,
                        )
                        outputs["loss/adaptive/coverage"] = (
                            center_coverage_loss(
                                adaptive_aux["utility_logits"], center_target
                            )
                            * self.adaptive_coverage_loss_weight
                        )
                        outputs["stats/adaptive/gt_center_recall"] = (
                            selected_center_recall(
                                adaptive_aux["tile_indices"], center_target
                            ).detach()
                        )
                    if box_target is not None:
                        box_target = box_target.to(
                            device=adaptive_aux["utility_logits"].device,
                            dtype=adaptive_aux["utility_logits"].dtype,
                        ).flatten(1)
                        if box_target.shape != adaptive_aux["utility_logits"].shape:
                            raise ValueError(
                                "adaptive_box_target must have one value per tile"
                            )
                        outputs["loss/adaptive/box_coverage"] = (
                            box_coverage_loss(
                                adaptive_aux["utility_logits"], box_target
                            )
                            * self.adaptive_box_coverage_loss_weight
                        )
                        outputs["stats/adaptive/box_target_mean"] = (
                            box_target.mean().detach()
                        )
                        outputs["stats/adaptive/box_support_tiles"] = (
                            (box_target > 0)
                            .sum(dim=1)
                            .float()
                            .mean()
                            .detach()
                        )
                        outputs["stats/adaptive/gt_box_recall"] = (
                            selected_box_recall(
                                adaptive_aux["tile_indices"], box_target
                            ).detach()
                        )
            for type, head in self.heads.items():
                if type == "object":
                    pred_dict = head(x, metas)
                    losses = head.loss(gt_bboxes_3d, gt_labels_3d, pred_dict)
                elif type == "map":
                    losses = head(x, gt_masks_bev)
                else:
                    raise ValueError(f"unsupported head: {type}")
                for name, val in losses.items():
                    if val.requires_grad:
                        outputs[f"loss/{type}/{name}"] = val * self.loss_scale[type]
                    else:
                        outputs[f"stats/{type}/{name}"] = val
            return outputs
        else:
            outputs = [{} for _ in range(batch_size)]
            for type, head in self.heads.items():
                if type == "object":
                    pred_dict = head(x, metas)
                    bboxes = head.get_bboxes(pred_dict, metas)
                    for k, (boxes, scores, labels) in enumerate(bboxes):
                        outputs[k].update(
                            {
                                "boxes_3d": boxes.to("cpu"),
                                "scores_3d": scores.cpu(),
                                "labels_3d": labels.cpu(),
                                'metas': metas[k]
                            }
                        )
                elif type == "map":
                    logits = head(x)
                    for k in range(batch_size):
                        outputs[k].update(
                            {
                                "masks_bev": logits[k].cpu(),
                                "gt_masks_bev": gt_masks_bev[k].cpu(),
                            }
                        )
                else:
                    raise ValueError(f"unsupported head: {type}")
            return outputs

