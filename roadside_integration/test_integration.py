"""CPU unit tests of routing/metrics only, not GPU or official-protocol validation."""
import ast
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np

ROOT = Path(__file__).resolve().parent / "overlay"
sys.path.insert(0, str(ROOT))
from evaluators.roadside_protocol import (normalize_protocol, validate_results,
                                          dair_sample_ids, augment_dair_metrics)
from evaluators.rcooper_eval import evaluate_arrays, rotated_bev_iou, _select_predictions


class IntegrationTests(unittest.TestCase):
    def test_python38_syntax(self):
        for path in ROOT.rglob("*.py"):
            options = {"feature_version": 8} if sys.version_info >= (3, 8) else {}
            ast.parse(path.read_text(encoding="utf-8"), filename=str(path), **options)

    def test_protocol(self):
        self.assertEqual(normalize_protocol("RCooper"), "rcooper")
        with self.assertRaises(ValueError):
            normalize_protocol("cooper_typo")

    def test_dair_ids(self):
        self.assertEqual(dair_sample_ids(["image/001892.jpg"]), [1892])
        with self.assertRaises(ValueError):
            dair_sample_ids(["image/000001.jpg", "other/000001.jpg"])

    def test_order(self):
        ds = SimpleNamespace(is_train=False, use_cbgs=False, infos=[{"sample_token": "a"}])
        result = {"boxes_3d": [], "scores_3d": [], "labels_3d": [], "metas": {"token": "a"}}
        validate_results(ds, [result])
        with self.assertRaises(ValueError):
            validate_results(ds, [])
        result["metas"]["token"] = "b"
        with self.assertRaises(ValueError):
            validate_results(ds, [result])

    def test_explicit_dair_mean(self):
        data = {"KITTI/Car_3D_moderate_strict": 42,
                "KITTI/Car_3D_moderate_loose": 70.4,
                "KITTI/Pedestrian_3D_moderate_loose": 56,
                "KITTI/Cyclist_3D_moderate_loose": 63.1}
        got = augment_dair_metrics(data, ["Car", "Pedestrian", "Cyclist"])
        self.assertEqual(got["dair/3d_mAP_moderate"], 42)
        self.assertAlmostEqual(got["dair/3d_mAP_moderate_loose"], (70.4 + 56 + 63.1) / 3)

    def test_bev_not_3d(self):
        box = np.array([0, 0, 0, 4, 2, 1, 0.0])
        high = box.copy(); high[2] = 100
        self.assertAlmostEqual(rotated_bev_iou(box, high), 1)
        distant = box.copy(); distant[0] = 20
        self.assertEqual(rotated_bev_iou(box, distant), 0)
        metrics = evaluate_arrays([(box[None], np.array([0.9]))], [box[None]])
        self.assertEqual(metrics["rcooper/AP@0.5"], 1)

    def test_rcooper_filter(self):
        boxes = np.zeros((3, 7))
        _, scores = _select_predictions(boxes, np.array([0.1, 0.9, 0.8]),
                                       np.array([0, 0, 1]), 0.2, 100)
        np.testing.assert_array_equal(scores, [0.9])

    def test_frame_order_differs_from_global(self):
        gt = np.array([[0, 0, 0, 4, 2, 1, 0]])
        false = np.array([[20, 0, 0, 4, 2, 1, 0]])
        metrics = evaluate_arrays([(false, np.array([0.2])), (gt, np.array([0.9]))],
                                  [np.empty((0, 7)), gt])
        self.assertAlmostEqual(metrics["rcooper/AP@0.5"], 0.5)
        self.assertAlmostEqual(metrics["rcooper_global/AP@0.5"], 1.0)

    def test_dataset_dispatch(self):
        tree = ast.parse((ROOT / "mmdet3d/datasets/v2x_dataset.py").read_text(encoding="utf-8"))
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "V2XDataset")
        method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "evaluate")
        namespace = {"validate_results": validate_results}
        module = ast.Module(body=[method], type_ignores=[])
        exec(compile(ast.fix_missing_locations(module), "dataset_method", "exec"), namespace)
        import evaluators.rcooper_eval as r
        original = r.evaluate_rcooper_dataset
        try:
            r.evaluate_rcooper_dataset = lambda *a, **k: {"routed": 1}
            ds = SimpleNamespace(is_train=False, use_cbgs=False, infos=[], eval_protocol="rcooper")
            self.assertEqual(namespace["evaluate"](ds, []), {"routed": 1})
        finally:
            r.evaluate_rcooper_dataset = original
        ds = SimpleNamespace(is_train=False, use_cbgs=False, infos=[], eval_protocol="dair_kitti",
                             result_root="unused", evaluator=SimpleNamespace(
                                 evaluate=lambda *a, **k: ({"dair/test": 2}, "test")))
        self.assertEqual(namespace["evaluate"](ds, []), {"dair/test": 2})

    def test_dair_explicit_ids(self):
        tree = ast.parse((ROOT / "evaluators/result2kitti.py").read_text(encoding="utf-8"))
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "kitti_evaluation")
        calls = [n for n in ast.walk(fn) if isinstance(n, ast.Call) and
                 isinstance(n.func, ast.Attribute) and n.func.attr == "get_label_annos"]
        self.assertTrue(any(any(k.arg == "image_ids" for k in call.keywords) for call in calls))


if __name__ == "__main__":
    unittest.main(verbosity=2)
