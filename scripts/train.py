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
import os
import random
import time
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from mmcv import Config
from torchpack import distributed as dist
from torchpack.environ import auto_set_run_dir, set_run_dir
from torchpack.utils.config import configs

from mmdet3d.apis import train_model
from mmdet3d.datasets import build_dataset
from mmdet3d.models import build_model
from mmdet3d.utils import get_root_logger, convert_sync_batchnorm, recursive_eval
import tinyq

def main():
    use_dist = 1
    parser = argparse.ArgumentParser()
    parser.add_argument("config", metavar="FILE", help="config file")
    parser.add_argument("--run-dir", metavar="DIR", help="run directory")
    parser.add_argument(
        "--mode",
        type=str,
        choices=["dense", "sparsity"],
        help="Training use dense or sparsity mode.",
    )
    parser.add_argument(
        "--eval-interval",
        type=int,
        default=None,
        help="Run validation and save a candidate checkpoint every N epochs.",
    )
    parser.add_argument(
        "--keep-best",
        type=int,
        default=None,
        help="Retain only the best K evaluated epoch checkpoints.",
    )
    parser.add_argument(
        "--best-metric",
        type=str,
        default=None,
        help="Numeric validation metric used to rank checkpoints.",
    )
    parser.add_argument(
        "--best-rule",
        type=str,
        choices=["greater", "less"],
        default="greater",
        help="Whether a greater or smaller metric is better.",
    )
    args, opts = parser.parse_known_args()
    if args.eval_interval is not None and args.eval_interval < 1:
        parser.error("--eval-interval must be positive")
    if args.keep_best is not None and args.keep_best < 1:
        parser.error("--keep-best must be positive")
    print(args)
    configs.load(args.config, recursive=False)
    configs.update(opts)

    cfg = Config(recursive_eval(configs), filename=args.config)
    checkpoint_policy = cfg.get("topk_checkpoint_config", {})
    args.eval_interval = (
        args.eval_interval if args.eval_interval is not None
        else int(cfg.get("evaluation", {}).get("interval", 5))
    )
    args.keep_best = (
        args.keep_best if args.keep_best is not None
        else int(checkpoint_policy.get("top_k", 3))
    )
    if args.best_metric is None:
        args.best_metric = checkpoint_policy.get("metric")
        if not args.best_metric:
            parser.error("Set topk_checkpoint_config.metric or --best-metric")

    # YAML represents a two-value target_ratio as a list, whereas MMCV 1.x
    # CyclicLrUpdaterHook accepts only a float or tuple.
    if cfg.get("lr_config", None) is not None:
        lr_policy = str(cfg.lr_config.get("policy", "")).lower()
        target_ratio = cfg.lr_config.get("target_ratio", None)
        if lr_policy == "cyclic" and isinstance(target_ratio, list):
            if len(target_ratio) not in (1, 2):
                raise ValueError(
                    "lr_config.target_ratio must contain one or two values, "
                    f"but got {target_ratio}"
                )
            cfg.lr_config.target_ratio = tuple(
                float(value) for value in target_ratio
            )

    # CheckpointHook writes one candidate at exactly the same interval as
    # DistEvalHook. TopKMetricCheckpointHook runs after evaluation, ranks that
    # candidate by a numeric DAIR metric and removes checkpoints outside Top-K.
    if cfg.get("evaluation", None) is None:
        cfg.evaluation = dict()
    cfg.evaluation["interval"] = args.eval_interval
    cfg.evaluation.pop("save_best", None)
    cfg.evaluation.pop("rule", None)
    if cfg.get("checkpoint_config", None) is None:
        cfg.checkpoint_config = dict()
    cfg.checkpoint_config["interval"] = args.eval_interval
    # The custom hook owns retention. The ordinary checkpoint hook must not
    # delete a candidate before its validation metric is produced.
    cfg.checkpoint_config["max_keep_ckpts"] = -1
    filename_tmpl = cfg.checkpoint_config.get(
        "filename_tmpl", "epoch_{}.pth"
    )
    cfg.topk_checkpoint_config = dict(
        metric=args.best_metric,
        top_k=args.keep_best,
        interval=args.eval_interval,
        rule=args.best_rule,
        filename_tmpl=filename_tmpl,
    )
    if use_dist:
        # Keep a single initialization point. The guard also makes the entry
        # script safe if an imported launcher has already initialized PyTorch.
        if not torch.distributed.is_initialized():
            dist.init()
        torch.backends.cudnn.benchmark = cfg.cudnn_benchmark
        torch.cuda.set_device(dist.local_rank())

    if args.run_dir is None:
        args.run_dir = auto_set_run_dir()
    else:
        set_run_dir(args.run_dir)
    cfg.run_dir = args.run_dir

    # dump config
    cfg.dump(os.path.join(cfg.run_dir, "configs.yaml"))

    # init the logger before other steps
    timestamp = time.strftime("%Y%m%d_%H%M%S", time.localtime())
    log_file = os.path.join(cfg.run_dir, f"{timestamp}.log")
    logger = get_root_logger(log_file=log_file)

    # log some basic info
    logger.info(f"Config:\n{cfg.pretty_text}")
    logger.info(
        "Validation/checkpoint policy: every %d epochs; retain best %d by "
        "%s (%s is better).",
        args.eval_interval,
        args.keep_best,
        args.best_metric,
        args.best_rule,
    )

    # set random seeds
    if cfg.seed is not None:
        logger.info(
            f"Set random seed to {cfg.seed}, "
            f"deterministic mode: {cfg.deterministic}"
        )
        random.seed(cfg.seed)
        np.random.seed(cfg.seed)
        torch.manual_seed(cfg.seed)
        if cfg.deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False

    datasets = [build_dataset(cfg.data.train)]

    model = build_model(cfg.model)
    model.find_unused_parameters= False
    model.init_weights()
    if cfg.get("sync_bn", None):
        if not isinstance(cfg["sync_bn"], dict):
            cfg["sync_bn"] = dict(exclude=[])
        model = convert_sync_batchnorm(model, exclude=cfg["sync_bn"]["exclude"])
        
    if args.mode == 'sparsity':
        tinyq.set_verbose()
        print('use sparsity mode')
        tinyq.replace_sparsity_modules(model)
        
    logger.info(f"Model:\n{model}")
    train_model(
        model,
        datasets,
        cfg,
        distributed=use_dist,
        validate=True,
        timestamp=timestamp,
    )

if __name__ == "__main__":
    main()
