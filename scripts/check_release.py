"""Validate the two standalone configurations; optionally smoke-test the decoder."""
import argparse
import ast
import copy
import importlib.util
import inspect
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_module(name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_config(path):
    import yaml
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    resolver = load_module("release_config", "mmdet3d/utils/config.py")
    return resolver.recursive_eval(copy.deepcopy(raw))


def check_config(path):
    c = load_config(path)
    m = c["model"]
    a = m["adaptive_bev"]
    cam = m["encoders"]["camera"]
    lidar = m["encoders"]["lidar"]
    head = m["heads"]["object"]
    assert cam["backbone"]["depth"] == 34
    assert a["enabled"] and a["replace_decoder"]
    assert c["load_from"] is None and c["resume_from"] is None
    assert c["max_epochs"] == c["runner"]["max_epochs"]
    assert m["fuser"]["out_channels"] == a["in_channels"]
    assert m["fuser"]["in_channels"] == [cam["vtransform"]["out_channels"], 64]
    assert head["in_channels"] == a["out_channels"]
    classes = [x for task in head["tasks"] for x in task]
    assert classes == c["object_classes"]
    assert len(head["test_cfg"]["nms_type"]) == len(head["tasks"])
    assert len(head["test_cfg"]["nms_scale"]) == len(head["tasks"])
    for task, scale in zip(head["tasks"], head["test_cfg"]["nms_scale"]):
        assert len(task) == len(scale)
    assert len(a["target_class_weights"]) == len(classes)
    assert a["uncertainty_channels"] == 4
    grid = a["bev_shape"]
    assert all(s % a["tile_size"] == 0 for s in grid)
    total = (grid[0] // a["tile_size"]) * (grid[1] // a["tile_size"])
    assert 0 < a["topk"] <= total and a["topk_schedule"] == []
    for axis, key in enumerate(("xbound", "ybound")):
        bound = cam["vtransform"][key]
        assert bound == a[key]
        assert abs((bound[1] - bound[0]) / bound[2] - grid[axis]) < 1e-5
        assert bound[:2] == [c["point_cloud_range"][axis], c["point_cloud_range"][axis + 3]]
        pitch = head["train_cfg"]["voxel_size"][axis] * head["train_cfg"]["out_size_factor"]
        assert abs(pitch - bound[2]) < 1e-5
        assert head["train_cfg"]["grid_size"][axis] // head["train_cfg"]["out_size_factor"] == grid[axis]
        assert abs(head["bbox_coder"]["voxel_size"][axis] * head["bbox_coder"]["out_size_factor"] - pitch) < 1e-5
        pillar_grid = round((bound[1] - bound[0]) / lidar["voxelize"]["voxel_size"][axis])
        assert lidar["backbone"]["pts_middle_encoder"]["output_shape"][axis] == pillar_grid
    assert lidar["voxelize"]["voxel_size"] == lidar["backbone"]["pts_voxel_encoder"]["voxel_size"]
    assert cam["vtransform"]["image_size"] == c["image_size"]
    assert cam["vtransform"]["feature_size"] == [d // 16 for d in c["image_size"]]
    for split in ("train", "val", "test"):
        d = c["data"][split]["dataset"]
        assert d["eval_protocol"] == c["eval_protocol"]
        assert d["object_classes"] == classes
        assert d["is_train"] == (split == "train")
        assert d["final_dim"] == c["image_size"]
    assert c["data"]["train"]["dataset"]["ann_file"] != c["data"]["val"]["dataset"]["ann_file"]
    text = json.dumps(c)
    assert "${" not in text and "/root/data1" not in text
    return c, {"config": path.name, "protocol": c["eval_protocol"], "bev_shape": grid,
               "pillar_shape": lidar["backbone"]["pts_middle_encoder"]["output_shape"],
               "regions": total, "topk": a["topk"], "epochs": c["max_epochs"],
               "metric": c["topk_checkpoint_config"]["metric"]}


def smoke_decoder(c, device):
    import torch
    torch.set_num_threads(2)
    module = load_module("release_adaptive", "mmdet3d/models/fusion_models/adaptive_bev.py")
    a = c["model"]["adaptive_bev"]
    names = inspect.signature(module.GeometryGuidedBudgetBEV).parameters
    model = module.GeometryGuidedBudgetBEV(**{k: v for k, v in a.items() if k in names}).to(device)
    torch.manual_seed(0)
    x = torch.randn(1, a["in_channels"], *a["bev_shape"], device=device)
    obs = torch.rand(1, 4, *a["bev_shape"], device=device)
    model.eval()
    with torch.no_grad():
        out, aux = model(x, obs)
        coarse = model.coarse_decoder(torch.nn.functional.avg_pool2d(x, a["coarse_scale"]))
        coarse = torch.nn.functional.interpolate(coarse, size=a["bev_shape"], mode="bilinear", align_corners=False)
        selected = aux["tile_indices"]
        assert selected.shape == (1, a["topk"])
        assert selected.unique().numel() == a["topk"]
        assert out.shape == (1, a["out_channels"], *a["bev_shape"])
        tiles = model._to_tiles(out)
        coarse_tiles = model._to_tiles(coarse)
        mask = torch.ones((1, model.num_tiles), dtype=torch.bool, device=device)
        mask.scatter_(1, selected, False)
        assert torch.equal(tiles[mask], coarse_tiles[mask]), "Unselected context changed"
        patches = model._extract_selected_patches(x, selected).flatten(0, 1)
        fine = model.fine_decoder(patches) + model.fine_skip(patches)
        h, t = a["halo_size"], a["tile_size"]
        fine = fine[:, :, h:h+t, h:h+t].reshape(1, a["topk"], a["out_channels"], t, t)
        assert torch.allclose(model._gather_tiles(tiles, selected), fine, atol=1e-5)
    model.train()
    model.zero_grad()
    out, _ = model(x, obs)
    out.square().mean().backward()
    grads = [p.grad for p in model.utility_head.parameters()]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)
    assert sum(float(g.abs().sum()) for g in grads) > 0, "No STE gradient"
    return {"decoder_forward_backward": "PASS", "topk_unique": True,
            "unselected_global_preserved": True, "core_writeback": True,
            "device": device, "torch": torch.__version__}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--smoke-decoder", action="store_true")
    p.add_argument("--device", default="cpu")
    p.add_argument("--build-model", action="store_true",
                   help="Needs the full installed MMDetection3D/CUDA environment; no training.")
    p.add_argument("--report", type=Path)
    args = p.parse_args()
    paths = sorted((ROOT / "configs").rglob("*"))
    assert [x.name for x in paths] == ["dair.yaml", "rcooper.yaml"], "configs/ must contain exactly two files"
    checked_python = 0
    for path in ROOT.rglob("*.py"):
        ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
        checked_python += 1
    checks = []
    metric_module = load_module("release_protocol", "evaluators/roadside_protocol.py")
    example_metrics = {
        "KITTI/Car_3D_moderate_strict": 52.0,
        "KITTI/Car_3D_moderate_loose": 70.4,
        "KITTI/Pedestrian_3D_moderate_loose": 56.0,
        "KITTI/Cyclist_3D_moderate_loose": 63.1,
    }
    actual = metric_module.augment_dair_metrics(
        example_metrics, ["Car", "Pedestrian", "Cyclist"]
    )
    assert abs(actual["dair/3d_mAP_moderate_loose"] - (70.4 + 56.0 + 63.1) / 3) < 1e-8
    ranking = load_module("release_ranking", "mmdet3d/utils/checkpoint_ranking.py")
    retained, dropped = ranking.rank_topk_records(
        [{"epoch": 5, "score": 0.8, "checkpoint": "epoch_5.pth"}],
        {"epoch": 10, "score": 0.6, "checkpoint": "epoch_10.pth"},
        1, "greater",
    )
    assert retained[0]["epoch"] == 5 and dropped[0]["epoch"] == 10
    for path in paths:
        cfg, check = check_config(path)
        if args.smoke_decoder:
            check.update(smoke_decoder(cfg, args.device))
        if args.build_model:
            import sys
            sys.path.insert(0, str(ROOT))
            from mmcv import Config
            from mmdet3d.models import build_model
            model = build_model(Config(cfg).model)
            check["parameters"] = sum(p.numel() for p in model.parameters())
            check["full_model_constructed"] = True
            del model
        checks.append(check)
    result = {"status": "PASS", "python_files_syntax_checked": checked_python,
              "dair_loose_metric_aggregation": "PASS",
              "checkpoint_ranking": "PASS",
              "configurations": checks, "real_data_evaluation": "NOT RUN",
              "full_model_cuda_inference": "NOT RUN"}
    output = json.dumps(result, indent=2)
    print(output)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(output + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
