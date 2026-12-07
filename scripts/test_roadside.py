"""Single-GPU FP32/FP16 testing; no quantization and no training-set loading."""
import argparse
import json
import sys
from functools import partial
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config", help="Actual full experiment config or recursive Torchpack YAML")
    p.add_argument("checkpoint", nargs="?", help="Trusted state-dict checkpoint")
    p.add_argument("--protocol", required=True, choices=("dair_kitti", "rcooper"))
    p.add_argument("--split", choices=("test", "val"), default="test")
    p.add_argument("--output", required=True, help="New/empty result directory")
    p.add_argument("--precision", choices=("config", "fp32", "fp16"), default="config")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--dair-score-threshold", type=float, default=None,
                   help="Optional override. Legacy default is >0.45; affects AP comparability.")
    p.add_argument("--predictions", help="Re-evaluate trusted result.pkl; no model forward")
    p.add_argument("--check-only", action="store_true", help="Validate dataset paths and protocol only")
    p.add_argument("--no-export-kitti", action="store_true", help="RCooper only; evaluate from PKL GT without TXT export")
    return p.parse_args()


def preflight(dataset, protocol):
    from evaluators.roadside_protocol import dair_sample_ids
    root = Path(dataset.data_root)
    cams = list(dataset.ida_aug_conf["cams"])
    if not dataset.infos:
        raise ValueError("Empty dataset")
    tokens = [str(info["sample_token"]) for info in dataset.infos]
    if len(set(tokens)) != len(tokens):
        raise ValueError("Duplicate sample tokens")
    ids = dair_sample_ids(tokens) if protocol == "dair_kitti" else None
    if protocol == "rcooper" and list(dataset.classes) != ["car"]:
        raise ValueError("Supplied RCooper evaluator assumes one merged class: object_classes: [car]")
    lidar_ids = set()
    for index, info in enumerate(dataset.infos):
        lidar = Path(info["lidar_infos"]["LIDAR_TOP"]["filename"])
        paths = [root / lidar]
        for cam in cams:
            paths.append(root / info["cam_infos"][cam]["filename"])
        if protocol == "dair_kitti":
            sid = "{:06d}".format(ids[index])
            paths.extend([root / "calib/camera_intrinsic" / (sid + ".json"),
                          root / "calib/virtuallidar_to_camera" / (sid + ".json"),
                          Path(dataset.evaluator.gt_label_path) / (sid + ".txt")])
        else:
            # Needed by the current loader even if KITTI export is disabled.
            paths.append(root / "training/calib" / (lidar.stem + ".txt"))
            if lidar.stem in lidar_ids:
                raise ValueError("Duplicate exported LiDAR file ID: " + lidar.stem)
            lidar_ids.add(lidar.stem)
            if "ann_infos" not in info:
                raise KeyError("RCooper requires ann_infos in validation PKL")
        for path in paths:
            if not path.is_file():
                raise FileNotFoundError("Frame {}: {}".format(tokens[index], path))
        if index == 0:
            from PIL import Image
            expected_size = (
                int(dataset.ida_aug_conf["W"]), int(dataset.ida_aug_conf["H"])
            )
            for cam in cams:
                image_path = root / info["cam_infos"][cam]["filename"]
                with Image.open(image_path) as image:
                    if image.size != expected_size:
                        raise ValueError(
                            "Source image {} has width/height {}, config expects {}. "
                            "Update source_image_width/source_image_height; do not "
                            "confuse source dimensions with final_dim.".format(
                                image_path, image.size, expected_size
                            )
                        )
    return {"frames": len(tokens), "first_token": tokens[0],
            "last_token": tokens[-1], "classes": list(dataset.classes), "cameras": cams}


def main():
    args = parse_args()
    if args.protocol != "dair_kitti" and args.dair_score_threshold is not None:
        raise ValueError("--dair-score-threshold is not a RCooper option")
    if args.protocol != "rcooper" and args.no_export_kitti:
        raise ValueError("DAIR requires KITTI conversion")
    if args.dair_score_threshold is not None and not 0 <= args.dair_score_threshold <= 1:
        raise ValueError("Score threshold must be in [0,1]")
    if not args.check_only and not args.predictions and not args.checkpoint:
        raise ValueError("Provide checkpoint or --predictions")
    out = Path(args.output).resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("Use a NEW/EMPTY --output to avoid mixing predictions: " + str(out))

    import mmcv
    import torch
    from mmcv import Config
    from torchpack.utils.config import configs
    from mmdet3d.utils import recursive_eval
    from mmdet3d.datasets import build_dataset, build_dataloader
    from mmdet3d.datasets.v2x_dataset import collate_fn
    from mmdet.apis import set_random_seed

    configs.load(args.config, recursive=False)
    cfg = Config(recursive_eval(configs), filename=args.config)
    node = cfg.data[args.split]
    if node.get("type") != "V2XDataset" or "dataset" not in node:
        raise ValueError("This entry requires the supplied V2XDataset schema, without wrappers")
    data_cfg = node.dataset
    old_protocol = data_cfg.get("eval_protocol", "dair_kitti")
    data_cfg.eval_protocol = args.protocol
    data_cfg.result_root = str(out)
    data_cfg.is_train = False
    data_cfg.use_cbgs = False
    if args.dair_score_threshold is not None:
        data_cfg.eval_score_threshold = args.dair_score_threshold
    set_random_seed(args.seed, deterministic=True)
    dataset = build_dataset(node)
    dataset.export_kitti_predictions = not args.no_export_kitti
    info = preflight(dataset, args.protocol)
    threshold = (dataset.evaluator.eval_score_threshold
                 if dataset.evaluator.eval_score_threshold is not None else 0.45)
    fp16 = (args.precision == "fp16" or
            (args.precision == "config" and cfg.get("fp16") is not None))
    report = dict(info, protocol=args.protocol, original_config_protocol=old_protocol,
                  config=str(Path(args.config).resolve()), checkpoint=args.checkpoint,
                  predictions=args.predictions, split=args.split, seed=args.seed,
                  precision="fp16" if fp16 else "fp32", batch_size=1,
                  quantized=False, timing="Not benchmarked by this entry",
                  score_threshold=threshold if args.protocol == "dair_kitti" else 0.20,
                  max_detections=100 if args.protocol == "rcooper" else "model config",
                  metric_scope=("KITTI R40: 2D/BEV/3D, strict and loose; percentages"
                                if args.protocol == "dair_kitti" else
                                "Supplied rotated BEV AP; fractions [0,1]; frame-order + global diagnostic"))
    out.mkdir(parents=True, exist_ok=True)
    cfg.dump(str(out / "resolved_config.yaml"))
    (out / "run_protocol.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if args.check_only:
        print("Dataset preflight passed. Model inference was NOT tested.")
        return
    if args.predictions:
        # Pickles/checkpoints can execute code: only load trusted experiment files.
        outputs = mmcv.load(args.predictions)
    else:
        from mmcv.parallel import MMDataParallel
        from mmcv.runner import load_checkpoint, wrap_fp16_model
        from mmdet3d.models import build_model
        from mmdet3d.apis import single_gpu_test
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA required for this model; use your original Linux environment")
        torch.cuda.set_device(0)
        cfg.model.pretrained = None
        cfg.model.train_cfg = None
        model = build_model(cfg.model, test_cfg=cfg.get("test_cfg"))
        if fp16:
            wrap_fp16_model(model)
        checkpoint = load_checkpoint(model, args.checkpoint, map_location="cpu", strict=True)
        saved_classes = checkpoint.get("meta", {}).get("CLASSES")
        if saved_classes is not None and list(saved_classes) != list(dataset.classes):
            raise ValueError("Checkpoint CLASSES differ from dataset class order")
        model.CLASSES = dataset.classes
        loader = build_dataloader(dataset, samples_per_gpu=1,
                                  workers_per_gpu=args.workers, dist=False, shuffle=False)
        loader.collate_fn = partial(collate_fn, is_return_depth=False)
        model = MMDataParallel(model.cuda(), device_ids=[0])
        outputs = single_gpu_test(model, loader)
        mmcv.dump(outputs, str(out / "results.pkl"))
    # V2XDataset validates length, token ordering and class-array lengths.
    metrics = dataset.evaluate(outputs)
    (out / "metrics.json").write_text(
        json.dumps({key: float(value) for key, value in metrics.items()}, indent=2),
        encoding="utf-8")
    print(metrics)


if __name__ == "__main__":
    main()
