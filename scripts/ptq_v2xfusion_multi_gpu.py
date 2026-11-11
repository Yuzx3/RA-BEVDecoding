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

import argparse
import copy
import inspect
import os
import warnings
import sys
import time
import mmcv
import torch
from torchpack.utils.config import configs
from torchpack import distributed as dist
from mmcv import Config, DictAction
from mmcv.cnn import fuse_conv_bn
from mmcv.parallel import MMDataParallel, MMDistributedDataParallel
from mmcv.runner import get_dist_info, init_dist, load_checkpoint, wrap_fp16_model
from mmdet3d.apis import single_gpu_test
from mmdet3d.datasets import build_dataloader, build_dataset
from mmdet3d.models import build_model
from mmdet.apis import multi_gpu_test, set_random_seed
from mmdet.datasets import replace_ImageToTensor
from mmdet3d.utils import recursive_eval
from mmdet3d.datasets.v2x_dataset import collate_fn
from functools import partial
from torch import nn
import quantize as quantize
import tinyq


class RuntimeFlopsCounter:
    """Count Conv/Linear operations from actual runtime tensor shapes.

    Convention:
        1 MAC = 1 multiplication + 1 addition = 2 FLOPs.

    Because hooks run on a real inference batch, dynamic modules such as the
    Top-K fine decoder are counted with the K and halo shapes actually used.
    Custom CUDA operators (voxelization, BEV pooling, scatter/gather and NMS)
    are not included.
    """

    CONV_TYPES = (nn.Conv1d, nn.Conv2d, nn.Conv3d)
    TRANSPOSE_CONV_TYPES = (
        nn.ConvTranspose1d,
        nn.ConvTranspose2d,
        nn.ConvTranspose3d,
    )

    def __init__(self):
        self.total_macs = 0
        self.total_flops = 0
        self.handles = []

    @staticmethod
    def _kernel_elements(kernel_size):
        if isinstance(kernel_size, int):
            return int(kernel_size)
        result = 1
        for value in kernel_size:
            result *= int(value)
        return result

    @staticmethod
    def _get_tensor(value):
        if torch.is_tensor(value):
            return value
        if isinstance(value, (list, tuple)):
            for item in value:
                tensor = RuntimeFlopsCounter._get_tensor(item)
                if tensor is not None:
                    return tensor
        if isinstance(value, dict):
            for item in value.values():
                tensor = RuntimeFlopsCounter._get_tensor(item)
                if tensor is not None:
                    return tensor
        return None

    def _conv_hook(self, module, inputs, output):
        output_tensor = self._get_tensor(output)
        if output_tensor is None:
            return

        kernel_elements = self._kernel_elements(module.kernel_size)
        kernel_macs = (
            kernel_elements * module.in_channels // module.groups
        )
        macs = int(output_tensor.numel()) * int(kernel_macs)
        flops = 2 * macs
        if module.bias is not None:
            flops += int(output_tensor.numel())

        self.total_macs += macs
        self.total_flops += flops

    def _transpose_conv_hook(self, module, inputs, output):
        input_tensor = self._get_tensor(inputs)
        if input_tensor is None:
            return

        kernel_elements = self._kernel_elements(module.kernel_size)
        channels_per_group = module.out_channels // module.groups
        macs = (
            int(input_tensor.numel())
            * int(channels_per_group)
            * int(kernel_elements)
        )
        flops = 2 * macs

        output_tensor = self._get_tensor(output)
        if module.bias is not None and output_tensor is not None:
            flops += int(output_tensor.numel())

        self.total_macs += macs
        self.total_flops += flops

    def _linear_hook(self, module, inputs, output):
        output_tensor = self._get_tensor(output)
        if output_tensor is None:
            return

        macs = int(output_tensor.numel()) * int(module.in_features)
        flops = 2 * macs
        if module.bias is not None:
            flops += int(output_tensor.numel())

        self.total_macs += macs
        self.total_flops += flops

    def start(self, model):
        self.total_macs = 0
        self.total_flops = 0
        self.stop()

        for module in model.modules():
            if isinstance(module, self.CONV_TYPES):
                self.handles.append(
                    module.register_forward_hook(self._conv_hook)
                )
            elif isinstance(module, self.TRANSPOSE_CONV_TYPES):
                self.handles.append(
                    module.register_forward_hook(self._transpose_conv_hook)
                )
            elif isinstance(module, nn.Linear):
                self.handles.append(
                    module.register_forward_hook(self._linear_hook)
                )

    def stop(self):
        for handle in self.handles:
            handle.remove()
        self.handles = []


def print_runtime_flops_summary(model, data_loader, prefix="Model"):
    """Run one real batch and print parameters, GMACs and GFLOPs."""

    try:
        data = next(iter(data_loader))
    except StopIteration:
        print("FLOPs measurement skipped: empty dataloader.")
        return None

    counter = RuntimeFlopsCounter()
    was_training = model.training
    model.eval()
    counter.start(model)

    outputs = None
    try:
        if torch.cuda.is_available():
            torch.cuda.synchronize()

        with torch.no_grad():
            outputs = model(
                return_loss=False,
                rescale=True,
                **data,
            )

        if torch.cuda.is_available():
            torch.cuda.synchronize()
    finally:
        counter.stop()
        if was_training:
            model.train()

    if isinstance(outputs, (list, tuple)):
        batch_size = max(len(outputs), 1)
    else:
        batch_size = 1

    macs_per_sample = counter.total_macs / batch_size
    flops_per_sample = counter.total_flops / batch_size

    base_model = model.module if hasattr(model, "module") else model
    total_params = sum(
        parameter.numel() for parameter in base_model.parameters()
    )
    trainable_params = sum(
        parameter.numel()
        for parameter in base_model.parameters()
        if parameter.requires_grad
    )

    result = {
        "batch_size": batch_size,
        "total_params": total_params,
        "trainable_params": trainable_params,
        "macs_per_sample": macs_per_sample,
        "flops_per_sample": flops_per_sample,
    }

    print("\n" + "=" * 72)
    print(f"{prefix} complexity summary")
    print(f"Measured batch size      : {batch_size}")
    print(f"Total parameters         : {total_params / 1e6:.3f} M")
    print(f"Trainable parameters     : {trainable_params / 1e6:.3f} M")
    print(f"Runtime-shape MACs       : {macs_per_sample / 1e9:.3f} GMAC/sample")
    print(f"Runtime-shape FLOPs      : {flops_per_sample / 1e9:.3f} GFLOPs/sample")
    print("FLOPs convention         : 1 MAC = 2 FLOPs")
    print("Counted operators        : Conv, ConvTranspose, Linear")
    print(
        "Not counted             : voxelization, BEV pooling, "
        "scatter/gather, Top-K sorting, NMS and custom CUDA operators"
    )
    print("=" * 72 + "\n")
    return result


class InferenceFPSTimer:
    """Measure CUDA-synchronized model forward time.

    The first ``warmup`` forward calls are excluded when enough test samples
    are available. Data loading and dataset evaluation are not included.
    """

    def __init__(self, warmup=10):
        self.warmup = max(int(warmup), 0)
        self.records = []
        self._start_time = None

    @staticmethod
    def _sync_cuda():
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    def before_forward(self, module, inputs):
        self._sync_cuda()
        self._start_time = time.perf_counter()

    def after_forward(self, module, inputs, output):
        self._sync_cuda()
        elapsed = time.perf_counter() - self._start_time

        # MMDetection normally returns one result per sample as a list/tuple.
        batch_size = len(output) if isinstance(output, (list, tuple)) else 1
        self.records.append((elapsed, batch_size))

    def summary(self):
        if not self.records:
            return None

        if len(self.records) > self.warmup:
            valid_records = self.records[self.warmup:]
            excluded = self.warmup
        else:
            valid_records = self.records
            excluded = 0

        total_time = sum(item[0] for item in valid_records)
        total_samples = sum(item[1] for item in valid_records)
        fps = total_samples / total_time if total_time > 0 else float("inf")
        latency_ms = total_time / total_samples * 1000 if total_samples > 0 else 0.0

        return {
            "fps": fps,
            "latency_ms": latency_ms,
            "samples": total_samples,
            "iterations": len(valid_records),
            "warmup_excluded": excluded,
            "forward_time": total_time,
        }


def print_fps_summary(timer, end_to_end_time, dataset_size, prefix="Test"):
    summary = timer.summary()
    print("\n" + "=" * 72)
    print(f"{prefix} speed summary")

    if summary is None:
        print("No model forward pass was recorded; FPS cannot be calculated.")
    else:
        print(
            f"Model forward FPS       : {summary['fps']:.2f} FPS "
            f"({summary['latency_ms']:.2f} ms/sample)"
        )
        print(f"Timed samples           : {summary['samples']}")
        print(f"Timed iterations        : {summary['iterations']}")
        print(f"Warm-up iterations skip : {summary['warmup_excluded']}")
        print(f"Accumulated forward time: {summary['forward_time']:.3f} s")

    end_to_end_fps = dataset_size / end_to_end_time if end_to_end_time > 0 else float("inf")
    end_to_end_latency_ms = (
        end_to_end_time / dataset_size * 1000 if dataset_size > 0 else 0.0
    )
    print(
        f"End-to-end test FPS     : {end_to_end_fps:.2f} FPS "
        f"({end_to_end_latency_ms:.2f} ms/sample)"
    )
    print(f"End-to-end test time    : {end_to_end_time:.3f} s")
    print("=" * 72 + "\n")


def replace_image_to_tensor_if_present(dataset_cfg):
    """Recursively update a test pipeline only when one is explicitly present.

    V2XDataset configs commonly keep preprocessing inside the dataset class and
    therefore do not expose a ``pipeline`` key.  The original test script
    unconditionally accessed that key for batch sizes greater than one, which
    made batched inference fail even though the model supports it.
    """

    if isinstance(dataset_cfg, (list, tuple)):
        for child_cfg in dataset_cfg:
            replace_image_to_tensor_if_present(child_cfg)
        return

    if not isinstance(dataset_cfg, dict):
        return

    if "pipeline" in dataset_cfg:
        dataset_cfg["pipeline"] = replace_ImageToTensor(dataset_cfg["pipeline"])

    if "dataset" in dataset_cfg:
        replace_image_to_tensor_if_present(dataset_cfg["dataset"])

    if "datasets" in dataset_cfg:
        replace_image_to_tensor_if_present(dataset_cfg["datasets"])


def _unwrap_dataset(dataset):
    """Unwrap common MMDetection dataset wrappers."""
    visited = set()
    current = dataset
    while hasattr(current, "dataset") and id(current) not in visited:
        visited.add(id(current))
        current = current.dataset
    return current


def _configure_v2x_real_dataset(
    dataset_cfg,
    eval_protocol,
    score_threshold,
):
    """Inject evaluation settings into every leaf V2X dataset config.

    Setting only a top-level ``evaluation_protocol`` variable does not pass
    the value to ``V2XDataset.__init__``.  The constructor expects the field
    name ``eval_protocol`` inside data.train/val/test.
    """
    configured = 0

    def visit(node):
        nonlocal configured
        if isinstance(node, dict):
            dataset_type = str(node.get("type", ""))
            is_v2x_dataset = (
                "V2XDataset" in dataset_type
                or "v2x" in dataset_type.lower()
                or (
                    "info_path" in node
                    and ("kitti_root" in node or "data_root" in node)
                )
                or (
                    "ann_file" in node
                    and (
                        "dataset_kitti_root" in node
                        or "dataset_root" in node
                    )
                )
            )
            if is_v2x_dataset:
                node["eval_protocol"] = eval_protocol
                if score_threshold is not None:
                    node["eval_score_threshold"] = float(score_threshold)
                configured += 1

            for child in node.values():
                visit(child)
        elif isinstance(node, (list, tuple)):
            for child in node:
                visit(child)

    visit(dataset_cfg)
    return configured


def _verify_v2x_real_evaluator(dataset):
    """Fail early instead of silently falling back to KITTI/Cyclist metrics."""
    base = _unwrap_dataset(dataset)
    dataset_protocol = getattr(base, "eval_protocol", None)
    evaluator = getattr(base, "evaluator", None)

    if dataset_protocol != "v2x_real":
        raise RuntimeError(
            "The test dataset did not receive eval_protocol='v2x_real'. "
            f"Actual value: {dataset_protocol!r}."
        )
    if evaluator is None:
        raise RuntimeError(
            "The test dataset has no evaluator instance; V2X-Real "
            "evaluation cannot run."
        )
    if getattr(evaluator, "eval_protocol", None) != "v2x_real":
        raise RuntimeError(
            "RoadSideEvaluator did not retain eval_protocol='v2x_real'. "
            "Replace evaluators/det_evaluators.py with the V2X-Real-aware "
            "version."
        )

    try:
        from evaluators.result2kitti import category_map_v2x_real
        from evaluators.v2x_real_eval import v2x_real_evaluation
    except (ImportError, ModuleNotFoundError) as error:
        raise RuntimeError(
            "V2X-Real evaluator files are incomplete. Required symbols: "
            "evaluators.result2kitti.category_map_v2x_real and "
            "evaluators.v2x_real_eval.v2x_real_evaluation."
        ) from error

    try:
        evaluate_source = inspect.getsource(type(evaluator).evaluate)
    except (OSError, TypeError):
        evaluate_source = ""
    if evaluate_source and "v2x_real_evaluation" not in evaluate_source:
        raise RuntimeError(
            "RoadSideEvaluator.evaluate() has no V2X-Real branch and would "
            "silently produce the old Car/Pedestrian/Cyclist KITTI table."
        )

    class_names = [
        str(name).lower() for name in getattr(base, "classes", [])
    ]
    expected_classes = ["car", "pedestrian", "truck"]
    if class_names and class_names != expected_classes:
        raise RuntimeError(
            "V2X-Real requires model/dataset classes "
            f"{expected_classes}, but the test dataset has {class_names}."
        )

    print("\n" + "=" * 72)
    print("V2X-REAL EVALUATION CHECK")
    print("dataset protocol        : v2x_real")
    print("evaluator protocol      : v2x_real")
    print("meta classes            : Car, Pedestrian, Truck")
    print("BEV IoU thresholds      : 0.3, 0.5")
    print("evaluator implementation: OK")
    print("=" * 72 + "\n")


def _set_runtime_eval_protocol(
    dataset,
    eval_protocol,
    score_threshold=None,
):
    """Set protocol on the built dataset and evaluator.

    Some older V2XFusion builders silently discard fields stored inside
    ``cfg.data.*.dataset``.  Applying the setting to the constructed objects
    makes inference independent of that builder-version difference.
    """
    base = _unwrap_dataset(dataset)
    setattr(base, "eval_protocol", eval_protocol)

    evaluator = getattr(base, "evaluator", None)
    if evaluator is None:
        raise RuntimeError(
            "The built V2X dataset has no evaluator. Check "
            "mmdet3d/datasets/v2x_dataset.py."
        )

    setattr(evaluator, "eval_protocol", eval_protocol)
    if score_threshold is not None:
        setattr(
            evaluator,
            "eval_score_threshold",
            float(score_threshold),
        )

    if eval_protocol == "v2x_real":
        setattr(
            evaluator,
            "current_classes",
            ["Car", "Pedestrian", "Truck"],
        )

    print(
        "Runtime evaluation protocol applied: "
        f"{eval_protocol!r}, score_threshold={score_threshold!r}"
    )


def print_dataset_info_debug(dataset, name):
    """Print the real info file/data root and one annotation convention."""
    base = _unwrap_dataset(dataset)
    print("\n" + "=" * 72)
    print(f"{name} dataset debug")
    print("dataset type :", type(base).__name__)
    print("data_root    :", getattr(base, "data_root", None))
    print("ann_file     :", getattr(base, "ann_file", None))

    infos = getattr(base, "infos", None)
    if infos is None:
        infos = getattr(base, "data_infos", None)
    if not infos:
        print("No infos/data_infos found on the unwrapped dataset.")
        print("=" * 72 + "\n")
        return

    for info_index, info in enumerate(infos):
        annotations = info.get("ann_infos", [])
        if not annotations:
            continue
        ann = annotations[0]
        print("info index   :", info_index)
        print("sample token :", info.get("sample_token"))
        print("category     :", ann.get("category_name"))
        print("info size    :", ann.get("size"))
        print("size meaning : expected nuScenes [width, length, height]")
        print("translation  :", ann.get("translation"))
        print("yaw_lidar    :", ann.get("yaw_lidar"))
        break
    else:
        print("No non-empty annotation was found.")
    print("=" * 72 + "\n")


def print_config_data_paths(cfg):
    """Print every configured info/annotation path without assuming schema."""
    print("\n" + "=" * 72)
    print("CONFIGURED DATA FILES")
    found = []

    def visit(value, path):
        if isinstance(value, dict):
            for key, child in value.items():
                child_path = f"{path}.{key}" if path else str(key)
                if str(key) in {"info_path", "ann_file"}:
                    found.append((child_path, child))
                visit(child, child_path)
        elif isinstance(value, (list, tuple)):
            for index, child in enumerate(value):
                visit(child, f"{path}[{index}]")

    config_root = getattr(cfg, "_cfg_dict", cfg)
    visit(config_root, "cfg")
    if found:
        for path, value in found:
            print(f"{path}: {value}")
    else:
        print("No info_path/ann_file entry was found in the config.")
    print("=" * 72 + "\n")


def _extract_box_object(result):
    """Support both direct and nested MMDetection3D result dictionaries."""
    if not isinstance(result, dict):
        return None
    if "boxes_3d" in result:
        return result["boxes_3d"]
    for key in ("img_bbox", "pts_bbox"):
        nested = result.get(key)
        if isinstance(nested, dict) and "boxes_3d" in nested:
            return nested["boxes_3d"]
    return None


def print_box_z_debug(outputs, max_samples=3):
    """Determine whether boxes_3d.tensor stores bottom or gravity center Z."""
    print("\n" + "=" * 72)
    print("BOX Z CONVENTION DEBUG")
    printed = 0

    for sample_index, result in enumerate(outputs):
        box_obj = _extract_box_object(result)
        if box_obj is None or len(box_obj) == 0:
            continue

        tensor = box_obj.tensor.detach().cpu()
        gravity = box_obj.gravity_center.detach().cpu()
        dims = box_obj.dims.detach().cpu()
        count = min(len(box_obj), 3)

        print(f"sample index: {sample_index}")
        for box_index in range(count):
            tensor_z = float(tensor[box_index, 2])
            gravity_z = float(gravity[box_index, 2])
            height = float(dims[box_index, 2])
            delta = gravity_z - tensor_z
            half_height = height / 2.0
            print(f"  box {box_index}")
            print("    tensor         :", tensor[box_index].tolist())
            print("    gravity_center :", gravity[box_index].tolist())
            print("    dims            :", dims[box_index].tolist())
            print(f"    gravity_z-tensor_z = {delta:.6f}")
            print(f"    height/2           = {half_height:.6f}")
            if abs(delta - half_height) <= max(1e-4, abs(half_height) * 1e-3):
                print("    conclusion: tensor Z is BOTTOM-CENTER")
            elif abs(delta) <= 1e-4:
                print("    conclusion: tensor Z is GEOMETRIC-CENTER")
            else:
                print("    conclusion: non-standard; inspect box class implementation")

        printed += 1
        if printed >= max_samples:
            break

    if printed == 0:
        print("No non-empty boxes_3d result was found.")
    print("=" * 72 + "\n")


def quantize_net(model):
    print("馃敟 start quantization 馃敟 ")
    quantize.quantize_encoders_lidar_branch(model.encoders.lidar.backbone)    
    quantize.quantize_encoders_camera_branch(model.encoders.camera)
    # quantize.replace_to_quantization_module(model.fuser)
    quantize.quantize_decoder(model.decoder)
    return model

def parse_args():
    parser = argparse.ArgumentParser(description="MMDet test (and eval) a model")
    parser.add_argument("config", help="test config file path")
    parser.add_argument("checkpoint", help="checkpoint file")
    parser.add_argument("--mode",  type=str, choices=["dense", "sparsity"], help="The checkpoint is in dense or sparsity mode.")
    parser.add_argument("--out", help="output result file in pickle format")
    parser.add_argument(
        "--fuse-conv-bn",
        action="store_true",
        help="Whether to fuse conv and bn, this will slightly increase"
        "the inference speed",
    )
    parser.add_argument(
        "--format-only",
        action="store_true",
        help="Format the output results without perform evaluation. It is"
        "useful when you want to format the result to a specific format and "
        "submit it to the test server",
    )
    parser.add_argument(
        "--eval",
        type=str,
        nargs="+",
        help='evaluation metrics, which depends on the dataset, e.g., "bbox",'
        ' "segm", "proposal" for COCO, and "mAP", "recall" for PASCAL VOC',
    )
    parser.add_argument("--show", action="store_true", help="show results")
    parser.add_argument("--show-dir", help="directory where results will be saved")
    parser.add_argument(
        "--gpu-collect",
        action="store_true",
        help="whether to use gpu to collect results.",
    )
    parser.add_argument(
        "--tmpdir",
        help="tmp directory used for collecting results from multiple "
        "workers, available when gpu-collect is not specified",
    )
    parser.add_argument("--seed", type=int, default=0, help="random seed")
    parser.add_argument(
        "--deterministic",
        action="store_true",
        help="whether to set deterministic options for CUDNN backend.",
    )
    parser.add_argument(
        "--cfg-options",
        nargs="+",
        action=DictAction,
        help="override some settings in the used config, the key-value pair "
        "in xxx=yyy format will be merged into config file. If the value to "
        'be overwritten is a list, it should be like key="[a,b]" or key=a,b '
        'It also allows nested list/tuple values, e.g. key="[(a,b),(c,d)]" '
        "Note that the quotation marks are necessary and that no white space "
        "is allowed.",
    )
    parser.add_argument(
        "--options",
        nargs="+",
        action=DictAction,
        help="custom options for evaluation, the key-value pair in xxx=yyy "
        "format will be kwargs for dataset.evaluate() function (deprecate), "
        "change to --eval-options instead.",
    )
    parser.add_argument(
        "--eval-options",
        nargs="+",
        action=DictAction,
        help="custom options for evaluation, the key-value pair in xxx=yyy "
        "format will be kwargs for dataset.evaluate() function",
    )
    parser.add_argument(
        "--launcher",
        choices=["none", "pytorch", "slurm", "mpi"],
        default="none",
        help="job launcher",
    )
    parser.add_argument("--local_rank", type=int, default=0)
    parser.add_argument(
        "--fps-warmup",
        type=int,
        default=10,
        help="number of initial inference iterations excluded from forward FPS",
    )
    parser.add_argument(
        "--eval-protocol",
        choices=["dair_kitti", "v2x_real"],
        default=None,
        help=(
            "evaluation protocol. When set, this value is injected into "
            "data.train/val/test before dataset construction"
        ),
    )
    parser.add_argument(
        "--eval-score-threshold",
        type=float,
        default=None,
        help=(
            "prediction score threshold used by result conversion; "
            "normally 0.2 for the current V2X-Real experiment"
        ),
    )
    parser.add_argument(
        "--save-ptq",
        default=None,
        help=(
            "optional path used to save a state-dict checkpoint after PTQ. "
            "The full MMDataParallel Python object is never serialized"
        ),
    )
    parser.add_argument(
        "--skip-ptq",
        action="store_true",
        help=(
            "evaluate the loaded checkpoint in FP16/FP32 without inserting "
            "or calibrating TinyQ quantizers"
        ),
    )
    args = parser.parse_args()
    if "LOCAL_RANK" not in os.environ:
        os.environ["LOCAL_RANK"] = str(args.local_rank)

    if args.options and args.eval_options:
        raise ValueError(
            "--options and --eval-options cannot be both specified, "
            "--options is deprecated in favor of --eval-options"
        )
    if args.options:
        warnings.warn("--options is deprecated in favor of --eval-options")
        args.eval_options = args.options
    return args


def main():
    args = parse_args()
    torch.backends.cudnn.benchmark = True

    configs.load(args.config, recursive=True)
    cfg = Config(recursive_eval(configs), filename=args.config)

    if args.cfg_options is not None:
        cfg.merge_from_dict(args.cfg_options)

    # This project normally launches jobs through torchpack.  With
    # ``torchpack dist-run -np N`` this initializes one process per GPU and
    # makes the distributed test sampler split the validation set correctly.
    # The existing ``--launcher`` path is retained for standard MMCV launchers.
    if args.launcher == "none":
        dist.init()
        local_rank = dist.local_rank()
        distributed = dist.size() > 1
    else:
        init_dist(args.launcher, **cfg.get("dist_params", {}))
        local_rank = int(os.environ.get("LOCAL_RANK", args.local_rank))
        _, world_size = get_dist_info()
        distributed = world_size > 1

    torch.cuda.set_device(local_rank)
    rank, world_size = get_dist_info()
    if rank == 0:
        print(cfg)

    eval_protocol = (
        args.eval_protocol
        or cfg.get("evaluation_protocol", None)
        or cfg.get("eval_protocol", None)
    )
    eval_score_threshold = (
        args.eval_score_threshold
        if args.eval_score_threshold is not None
        else cfg.get("evaluation_score_threshold", None)
    )

    if eval_protocol is not None:
        configured_datasets = _configure_v2x_real_dataset(
            cfg.data,
            eval_protocol=eval_protocol,
            score_threshold=eval_score_threshold,
        )
        if configured_datasets == 0:
            raise RuntimeError(
                "No V2X dataset config was found under cfg.data, so the "
                f"requested protocol {eval_protocol!r} could not be applied."
            )
        print(
            f"Applied eval_protocol={eval_protocol!r} to "
            f"{configured_datasets} dataset config(s)."
        )
        if eval_score_threshold is not None:
            print(
                "Applied eval_score_threshold="
                f"{float(eval_score_threshold):.3f}."
            )

    if rank == 0:
        print_config_data_paths(cfg)
    # set cudnn_benchmark
    if cfg.get("cudnn_benchmark", False):
        torch.backends.cudnn.benchmark = True

    cfg.model.pretrained = None
    # in case the test dataset is concatenated
    # Prefer an explicit test value, then fall back to data.samples_per_gpu.
    # The old implementation ignored the top-level value and silently used 1.
    samples_per_gpu = int(cfg.data.get("samples_per_gpu", 1))
    if isinstance(cfg.data.test, dict):
        cfg.data.test.test_mode = True
        samples_per_gpu = int(
            cfg.data.test.pop("samples_per_gpu", samples_per_gpu)
        )
        if samples_per_gpu > 1:
            replace_image_to_tensor_if_present(cfg.data.test)
    elif isinstance(cfg.data.test, list):
        for ds_cfg in cfg.data.test:
            ds_cfg.test_mode = True
        samples_per_gpu = max(
            [
                int(ds_cfg.pop("samples_per_gpu", samples_per_gpu))
                for ds_cfg in cfg.data.test
            ]
        )
        if samples_per_gpu > 1:
            replace_image_to_tensor_if_present(cfg.data.test)

    if rank == 0:
        print("\n" + "=" * 72)
        print(f"Distributed inference : {distributed}")
        print(f"World size            : {world_size}")
        print(f"Batch per GPU         : {samples_per_gpu}")
        print(f"Global test batch     : {samples_per_gpu * world_size}")
        print(f"Workers per GPU       : {cfg.data.workers_per_gpu}")
        print("=" * 72 + "\n")

    # set random seeds
    if args.seed is not None:
        set_random_seed(args.seed, deterministic=args.deterministic)

    # build the dataloader
    # The training dataset is required only for PTQ calibration.  Every rank
    # intentionally uses the same non-sharded calibration loader so that all
    # quantizers receive identical calibration samples before DDP inference.
    data_loader_train = None
    if not args.skip_ptq:
        dataset_train = build_dataset(cfg.data.train)
        data_loader_train = build_dataloader(
            dataset_train,
            samples_per_gpu=samples_per_gpu,
            workers_per_gpu=cfg.data.workers_per_gpu,
            dist=False,
            shuffle=False,
        )
        data_loader_train.collate_fn = partial(
            collate_fn, is_return_depth=False
        )
        if rank == 0:
            print_dataset_info_debug(dataset_train, "TRAIN")
    
    
    dataset = build_dataset(cfg.data.test)
    data_loader = build_dataloader(
        dataset,
        samples_per_gpu=samples_per_gpu,
        workers_per_gpu=cfg.data.workers_per_gpu,
        dist=distributed,
        shuffle=False,
    )
    data_loader.collate_fn = partial(collate_fn,is_return_depth=False)
    if rank == 0:
        print_dataset_info_debug(dataset, "TEST")
    if eval_protocol is not None:
        _set_runtime_eval_protocol(
            dataset,
            eval_protocol=eval_protocol,
            score_threshold=eval_score_threshold,
        )
    if eval_protocol == "v2x_real":
        _verify_v2x_real_evaluator(dataset)

    # build the model and load checkpoint
    cfg.model.train_cfg = None
    model = build_model(cfg.model, test_cfg=cfg.get("test_cfg"))

    fp16_cfg = cfg.get("fp16", None)
    if fp16_cfg is not None:
        wrap_fp16_model(model)
    checkpoint = load_checkpoint(model, args.checkpoint, strict= True, map_location="cpu")
    if args.fuse_conv_bn:
        model = fuse_conv_bn(model)

    if "CLASSES" in checkpoint.get("meta", {}):
        model.CLASSES = checkpoint["meta"]["CLASSES"]
    else:
        model.CLASSES = dataset.classes
    
    model = model.cuda()
    if args.mode == 'sparsity':
        tinyq.replace_sparsity_modules(model)
        tinyq.slinker(model).recompute_mask
        tinyq.slinker(model).sparsify_weight
        model = tinyq.remove_sparsity_modules(model)
    if not args.skip_ptq:
        model = quantize_net(model)

    if not distributed:
        model = MMDataParallel(model, device_ids=[local_rank])

        if not args.skip_ptq:
            print(" start calibrate ")
            quantize.set_quantizer_fast(model)
            quantize.calibrate_model(model, data_loader_train, 0, None, 10)
            quantize.print_quantizer_status(model)

        # FLOPs are measured in a separate forward pass. Hooks are removed
        # before FPS timing, so complexity counting does not affect latency.
        complexity_result = print_runtime_flops_summary(
            model,
            data_loader,
            prefix=(
                "GeoBudget-BEV FP32/FP16"
                if args.skip_ptq
                else "PTQ GeoBudget-BEV"
            ),
        )

        # Register timing hooks only after calibration and FLOPs measurement.
        # This keeps calibration/counting overhead out of the FPS result.
        fps_timer = InferenceFPSTimer(warmup=args.fps_warmup)
        pre_hook = model.register_forward_pre_hook(fps_timer.before_forward)
        post_hook = model.register_forward_hook(fps_timer.after_forward)

        torch.cuda.synchronize()
        test_start = time.perf_counter()
        outputs = single_gpu_test(model, data_loader)
        torch.cuda.synchronize()
        end_to_end_time = time.perf_counter() - test_start

        pre_hook.remove()
        post_hook.remove()
        print_fps_summary(
            fps_timer,
            end_to_end_time=end_to_end_time,
            dataset_size=len(dataset),
            prefix="Single-GPU test",
        )
    else:
        model = MMDistributedDataParallel(
            model.cuda(),
            device_ids=[local_rank],
            broadcast_buffers=False,
        )

        # Every rank uses the same non-sharded calibration loader, keeping
        # quantizer parameters identical before distributed evaluation.
        if not args.skip_ptq:
            if rank == 0:
                print(" start distributed calibration ")
            quantize.set_quantizer_fast(model)
            quantize.calibrate_model(model, data_loader_train, 0, None, 10)
            if rank == 0:
                quantize.print_quantizer_status(model)
            torch.distributed.barrier()

        fps_timer = InferenceFPSTimer(warmup=args.fps_warmup)
        pre_hook = model.register_forward_pre_hook(fps_timer.before_forward)
        post_hook = model.register_forward_hook(fps_timer.after_forward)

        torch.distributed.barrier()
        torch.cuda.synchronize()
        test_start = time.perf_counter()
        outputs = multi_gpu_test(model, data_loader, args.tmpdir, args.gpu_collect)
        torch.cuda.synchronize()
        end_to_end_time = time.perf_counter() - test_start

        # Use the slowest rank's elapsed time for a correct global throughput.
        elapsed_tensor = torch.tensor(
            [end_to_end_time], dtype=torch.float64, device="cuda"
        )
        torch.distributed.all_reduce(
            elapsed_tensor, op=torch.distributed.ReduceOp.MAX
        )
        end_to_end_time = float(elapsed_tensor.item())

        pre_hook.remove()
        post_hook.remove()
        if rank == 0:
            print_fps_summary(
                fps_timer,
                end_to_end_time=end_to_end_time,
                dataset_size=len(dataset),
                prefix=f"Distributed test ({world_size} GPUs)",
            )

    if rank == 0:
        print_box_z_debug(outputs, max_samples=3)
        if args.save_ptq:
            save_dir = os.path.dirname(os.path.abspath(args.save_ptq))
            mmcv.mkdir_or_exist(save_dir)
            base_model = model.module if hasattr(model, "module") else model
            torch.save(
                {
                    "state_dict": base_model.state_dict(),
                    "meta": {
                        "CLASSES": list(getattr(base_model, "CLASSES", [])),
                        "eval_protocol": eval_protocol,
                    },
                },
                args.save_ptq,
            )
            print(f"PTQ state-dict checkpoint saved to {args.save_ptq}")

        if args.out:
            print(f"\nwriting results to {args.out}")
            mmcv.dump(outputs, args.out)
        kwargs = {} if args.eval_options is None else args.eval_options
        if args.format_only:
            dataset.format_results(outputs, **kwargs)
        else:
            eval_kwargs = cfg.get("evaluation", {}).copy()
            # hard-code way to remove EvalHook args
            for key in [
                "interval",
                "tmpdir",
                "start",
                "gpu_collect",
                "save_best",
                "rule",
            ]:
                eval_kwargs.pop(key, None)
            if args.eval is not None:
                eval_kwargs["metric"] = args.eval
            eval_kwargs.update(kwargs)
            evaluation_result = dataset.evaluate(outputs, **eval_kwargs)
            print(evaluation_result)

if __name__ == "__main__":
    main()


'''
CUDA_VISIBLE_DEVICES=0,1 \
torchpack dist-run -np 2 \
python scripts/ptq_v2xfusion_multi_gpu.py \
/root/data1/bevfusion/runs/v2x-real-i-83/a1.yaml \
/root/data1/bevfusion/runs/v2x-real-i-83/epoch_10.pth \
--skip-ptq \
--fuse-conv-bn \
--gpu-collect \
--eval-protocol v2x_real \
--eval-score-threshold 0.0
'''