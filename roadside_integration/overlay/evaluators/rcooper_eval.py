"""RCooper single-class AP evaluator for GeoBudget-BEV.

This module intentionally reproduces the public RCooper detector evaluator's
rotated BEV polygon matching and VOC-2010 integral AP.  It returns:

* ``rcooper_official/AP@...``: official ordering (detections sorted per frame,
  then frames concatenated in dataset order), used for benchmark comparison;
* ``rcooper/AP@...``: compatibility alias for older training configs;
* ``rcooper_global/AP@...``: globally score-sorted AP, recommended as a
  supplementary diagnostic only, not the official RCooper headline result.
"""

from __future__ import annotations

import math
import json
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

import numpy as np


IOU_THRESHOLDS = (0.3, 0.5, 0.7)
OFFICIAL_SCORE_THRESHOLD = 0.20
OFFICIAL_MAX_DETECTIONS = 100


def _official_limits(dataset):
    """Return fixed public-protocol limits, independent of training config.

    Older training configs set ``eval_score_threshold=0.0`` to inspect every
    decoded box.  Allowing that diagnostic setting to leak into the headline
    metric makes the legacy frame-concatenated AP collapse.  The official
    metric therefore always applies the public inference limits here.
    """
    del dataset
    return OFFICIAL_SCORE_THRESHOLD, OFFICIAL_MAX_DETECTIONS


def _select_predictions(boxes, scores, labels, score_threshold, max_detections):
    """Filter one frame, then preserve RCooper's descending score order."""
    indices = np.flatnonzero(
        np.logical_and(labels == 0, scores >= score_threshold)
    )
    if len(indices):
        indices = indices[np.argsort(-scores[indices], kind="mergesort")]
        indices = indices[:max_detections]
    return boxes[indices], scores[indices]


def _read_kitti_calibration(path: Path):
    """Read P2/R0_rect/Tr_velo_to_cam from a converted RCooper calib file."""
    values = {}
    with path.open("r", encoding="utf-8") as stream:
        for raw_line in stream:
            if ":" not in raw_line:
                continue
            key, raw_values = raw_line.split(":", 1)
            values[key.strip()] = np.asarray(
                [float(value) for value in raw_values.split()],
                dtype=np.float64,
            )

    missing = [
        key for key in ("P2", "R0_rect", "Tr_velo_to_cam")
        if key not in values
    ]
    if missing:
        raise ValueError(
            f"Calibration {path} is missing fields: {', '.join(missing)}"
        )

    projection = values["P2"].reshape(3, 4)
    rectification = values["R0_rect"].reshape(3, 3)
    lidar_to_camera = values["Tr_velo_to_cam"].reshape(3, 4)
    return projection, rectification, lidar_to_camera


def _wrap_angle(angle: float) -> float:
    return float((angle + math.pi) % (2.0 * math.pi) - math.pi)


def _lidar_box_corners_3d(box: Sequence[float]) -> np.ndarray:
    """Build 8 corners for [x,y,z,length,width,height,yaw].

    GeoBudget-BEV's LiDARInstance3DBoxes store z at the bottom center.
    """
    x, y, z, length, width, height, yaw = np.asarray(
        box, dtype=np.float64
    )[:7]
    x_corners = np.asarray(
        [length / 2, length / 2, -length / 2, -length / 2] * 2
    )
    y_corners = np.asarray(
        [width / 2, -width / 2, -width / 2, width / 2] * 2
    )
    z_corners = np.asarray([0.0] * 4 + [height] * 4)
    cosine, sine = math.cos(yaw), math.sin(yaw)
    rotation = np.asarray(
        [[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    corners = rotation @ np.vstack((x_corners, y_corners, z_corners))
    corners += np.asarray([[x], [y], [z]], dtype=np.float64)
    return corners.T


def _transform_lidar_points(
    points: np.ndarray,
    rectification: np.ndarray,
    lidar_to_camera: np.ndarray,
) -> np.ndarray:
    homogeneous = np.concatenate(
        (points, np.ones((len(points), 1), dtype=np.float64)), axis=1
    )
    camera = (lidar_to_camera @ homogeneous.T).T
    return (rectification @ camera.T).T


def _project_box_2d(
    box: Sequence[float],
    projection: np.ndarray,
    rectification: np.ndarray,
    lidar_to_camera: np.ndarray,
    image_width: int,
    image_height: int,
) -> np.ndarray:
    corners_camera = _transform_lidar_points(
        _lidar_box_corners_3d(box), rectification, lidar_to_camera
    )
    valid = corners_camera[:, 2] > 1e-5
    if not np.any(valid):
        return np.zeros(4, dtype=np.float64)

    corners_homogeneous = np.concatenate(
        (
            corners_camera[valid],
            np.ones((int(valid.sum()), 1), dtype=np.float64),
        ),
        axis=1,
    )
    projected = (projection @ corners_homogeneous.T).T
    projected = projected[:, :2] / projected[:, 2:3]
    minimum = projected.min(axis=0)
    maximum = projected.max(axis=0)
    x1 = np.clip(minimum[0], 0.0, max(float(image_width - 1), 0.0))
    y1 = np.clip(minimum[1], 0.0, max(float(image_height - 1), 0.0))
    x2 = np.clip(maximum[0], 0.0, max(float(image_width - 1), 0.0))
    y2 = np.clip(maximum[1], 0.0, max(float(image_height - 1), 0.0))
    return np.asarray([x1, y1, x2, y2], dtype=np.float64)


def export_rcooper_kitti_predictions(dataset, results):
    """Write one KITTI-format prediction txt for every evaluated frame."""
    result_root = getattr(dataset, "result_root", None)
    if not result_root:
        return None, 0

    output_root = Path(result_root)
    data_dir = output_root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    # A result_root may be reused across validation epochs. Remove only old
    # prediction txt files so frames from an earlier run cannot be mixed in.
    for old_prediction in data_dir.glob("*.txt"):
        old_prediction.unlink()

    score_threshold, max_detections = _official_limits(dataset)
    manifest = []

    for index, result in enumerate(results):
        info = dataset.infos[index]
        lidar_filename = info["lidar_infos"]["LIDAR_TOP"]["filename"]
        sample_id = Path(lidar_filename).stem
        calibration_path = (
            Path(dataset.data_root) / "training" / "calib" / f"{sample_id}.txt"
        )
        projection, rectification, lidar_to_camera = _read_kitti_calibration(
            calibration_path
        )

        camera_name = "CAM_FRONT"
        if camera_name not in info["cam_infos"]:
            camera_name = next(iter(info["cam_infos"]))
        camera_info = info["cam_infos"][camera_name]
        image_width = int(camera_info.get("width", 0))
        image_height = int(camera_info.get("height", 0))

        boxes = result["boxes_3d"].tensor.detach().cpu().numpy()
        scores = result["scores_3d"].detach().cpu().numpy()
        labels = result["labels_3d"].detach().cpu().numpy()
        boxes, scores = _select_predictions(
            boxes, scores, labels, score_threshold, max_detections
        )

        lines = []
        for box, score in zip(boxes, scores):
            x, y, z, length, width, height, yaw = np.asarray(
                box, dtype=np.float64
            )[:7]
            bottom_camera = _transform_lidar_points(
                np.asarray([[x, y, z]], dtype=np.float64),
                rectification,
                lidar_to_camera,
            )[0]

            heading_lidar = np.asarray(
                [math.cos(yaw), math.sin(yaw), 0.0], dtype=np.float64
            )
            camera_rotation = rectification @ lidar_to_camera[:, :3]
            heading_camera = camera_rotation @ heading_lidar
            # KITTI rotation_y is the yaw of the object's local +x (length)
            # axis around camera +y.  Under KITTI's camera convention the
            # heading is [cos(ry), 0, -sin(ry)], hence atan2(-z, x).
            # Using atan2(x, z) rotates every box by pi/2 and visually swaps
            # its length and width.
            rotation_y = _wrap_angle(
                math.atan2(-heading_camera[2], heading_camera[0])
            )
            alpha = _wrap_angle(
                rotation_y
                - math.atan2(float(bottom_camera[0]), float(bottom_camera[2]))
            )
            bbox = _project_box_2d(
                box,
                projection,
                rectification,
                lidar_to_camera,
                image_width,
                image_height,
            )

            # KITTI detection format:
            # type trunc occl alpha bbox(4) h w l location(3) ry score
            values = [
                "Car",
                "0.00",
                "0",
                f"{alpha:.6f}",
                *(f"{value:.6f}" for value in bbox),
                f"{height:.6f}",
                f"{width:.6f}",
                f"{length:.6f}",
                f"{bottom_camera[0]:.6f}",
                f"{bottom_camera[1]:.6f}",
                f"{bottom_camera[2]:.6f}",
                f"{rotation_y:.6f}",
                f"{float(score):.6f}",
            ]
            lines.append(" ".join(values))

        prediction_path = data_dir / f"{sample_id}.txt"
        prediction_path.write_text(
            "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8"
        )
        manifest.append(
            {
                "sample_id": sample_id,
                "sample_token": str(info.get("sample_token", sample_id)),
                "prediction_file": str(prediction_path),
                "num_predictions": len(lines),
            }
        )

    with (output_root / "rcooper_prediction_manifest.json").open(
        "w", encoding="utf-8"
    ) as stream:
        json.dump(manifest, stream, indent=2, ensure_ascii=False)
    return data_dir, len(manifest)


def _cross2d(first: np.ndarray, second: np.ndarray) -> float:
    """Scalar 2-D cross product without NumPy's deprecated array path."""
    return float(first[0] * second[1] - first[1] * second[0])


def _box_corners(box: Sequence[float]) -> np.ndarray:
    """Return four CCW BEV corners for [x,y,z,l,w,h,yaw,...]."""
    x, y, _, length, width, _, yaw = np.asarray(box, dtype=np.float64)[:7]
    local = np.asarray(
        [
            [length / 2, width / 2],
            [-length / 2, width / 2],
            [-length / 2, -width / 2],
            [length / 2, -width / 2],
        ],
        dtype=np.float64,
    )
    cosine, sine = math.cos(yaw), math.sin(yaw)
    rotation = np.asarray([[cosine, -sine], [sine, cosine]])
    return local @ rotation.T + np.asarray([x, y])


def _signed_area(polygon: np.ndarray) -> float:
    if len(polygon) < 3:
        return 0.0
    return 0.5 * float(
        np.sum(
            polygon[:, 0] * np.roll(polygon[:, 1], -1)
            - polygon[:, 1] * np.roll(polygon[:, 0], -1)
        )
    )


def _line_intersection(start, end, clip_start, clip_end) -> np.ndarray:
    direction = end - start
    clip_direction = clip_end - clip_start
    denominator = _cross2d(direction, clip_direction)
    if abs(denominator) < 1e-12:
        return end
    t = _cross2d(clip_start - start, clip_direction) / denominator
    return start + t * direction


def _convex_intersection(subject: np.ndarray, clip: np.ndarray) -> np.ndarray:
    output = subject.copy()
    if _signed_area(clip) < 0:
        clip = clip[::-1]
    for index in range(len(clip)):
        clip_start = clip[index]
        clip_end = clip[(index + 1) % len(clip)]
        input_polygon = output
        if len(input_polygon) == 0:
            break
        output_points = []
        start = input_polygon[-1]

        def inside(point):
            edge = clip_end - clip_start
            relative = point - clip_start
            return _cross2d(edge, relative) >= -1e-9

        for end in input_polygon:
            if inside(end):
                if not inside(start):
                    output_points.append(
                        _line_intersection(start, end, clip_start, clip_end)
                    )
                output_points.append(end)
            elif inside(start):
                output_points.append(
                    _line_intersection(start, end, clip_start, clip_end)
                )
            start = end
        output = np.asarray(output_points, dtype=np.float64).reshape(-1, 2)
    return output


def rotated_bev_iou(box1: Sequence[float], box2: Sequence[float]) -> float:
    polygon1 = _box_corners(box1)
    polygon2 = _box_corners(box2)
    area1 = abs(_signed_area(polygon1))
    area2 = abs(_signed_area(polygon2))
    intersection = abs(_signed_area(_convex_intersection(polygon1, polygon2)))
    union = area1 + area2 - intersection
    return 0.0 if union <= 0 else float(intersection / union)


def _match_frame(
    predicted_boxes: np.ndarray,
    scores: np.ndarray,
    gt_boxes: np.ndarray,
    threshold: float,
) -> Tuple[List[int], List[int], List[float]]:
    order = np.argsort(-scores)
    remaining = list(range(len(gt_boxes)))
    tp, fp, ordered_scores = [], [], []
    for prediction_index in order:
        ordered_scores.append(float(scores[prediction_index]))
        if not remaining:
            tp.append(0)
            fp.append(1)
            continue
        ious = [
            rotated_bev_iou(predicted_boxes[prediction_index], gt_boxes[index])
            for index in remaining
        ]
        best_local = int(np.argmax(ious))
        if ious[best_local] >= threshold:
            tp.append(1)
            fp.append(0)
            remaining.pop(best_local)
        else:
            tp.append(0)
            fp.append(1)
    return tp, fp, ordered_scores


def _voc_integral_ap(tp, fp, total_gt: int, scores=None) -> float:
    if total_gt <= 0:
        return 0.0
    tp = np.asarray(tp, dtype=np.float64)
    fp = np.asarray(fp, dtype=np.float64)
    if scores is not None and len(scores):
        order = np.argsort(-np.asarray(scores, dtype=np.float64))
        tp, fp = tp[order], fp[order]
    tp = np.cumsum(tp)
    fp = np.cumsum(fp)
    recall = tp / float(total_gt)
    precision = tp / np.maximum(tp + fp, 1e-12)
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([0.0], precision, [0.0]))
    for index in range(len(mpre) - 2, -1, -1):
        mpre[index] = max(mpre[index], mpre[index + 1])
    changed = np.where(mrec[1:] != mrec[:-1])[0] + 1
    return float(np.sum((mrec[changed] - mrec[changed - 1]) * mpre[changed]))


def evaluate_arrays(
    prediction_frames: Iterable[Tuple[np.ndarray, np.ndarray]],
    gt_frames: Iterable[np.ndarray],
    thresholds: Sequence[float] = IOU_THRESHOLDS,
):
    prediction_frames = list(prediction_frames)
    gt_frames = list(gt_frames)
    if len(prediction_frames) != len(gt_frames):
        raise ValueError("Prediction and GT frame counts differ")
    metrics = {}
    for threshold in thresholds:
        all_tp, all_fp, all_scores = [], [], []
        total_gt = 0
        for (boxes, scores), gt_boxes in zip(prediction_frames, gt_frames):
            frame_tp, frame_fp, frame_scores = _match_frame(
                np.asarray(boxes), np.asarray(scores), np.asarray(gt_boxes), threshold
            )
            all_tp.extend(frame_tp)
            all_fp.extend(frame_fp)
            all_scores.extend(frame_scores)
            total_gt += len(gt_boxes)
        official_ap = _voc_integral_ap(all_tp, all_fp, total_gt)
        # rcooper/AP is retained as a compatibility alias for old configs.
        metrics[f"rcooper_official/AP@{threshold:.1f}"] = official_ap
        metrics[f"rcooper/AP@{threshold:.1f}"] = official_ap
        metrics[f"rcooper_global/AP@{threshold:.1f}"] = _voc_integral_ap(
            all_tp, all_fp, total_gt, scores=all_scores
        )
    return metrics


def evaluate_rcooper_dataset(dataset, results, logger=None):
    """Evaluate CenterHead output with the public RCooper AP procedure."""
    from evaluators.roadside_protocol import validate_results
    validate_results(dataset, results)
    if list(dataset.classes) != ["car"]:
        raise ValueError("RCooper evaluator requires object_classes: [car]")
    if getattr(dataset, "export_kitti_predictions", True):
        prediction_dir, exported_frames = export_rcooper_kitti_predictions(dataset, results)
    else:
        prediction_dir, exported_frames = None, 0
    prediction_frames = []
    gt_frames = []
    cams = list(dataset.ida_aug_conf["cams"])
    score_threshold, max_detections = _official_limits(dataset)
    for index, result in enumerate(results):
        boxes = result["boxes_3d"].tensor.detach().cpu().numpy()
        scores = result["scores_3d"].detach().cpu().numpy()
        labels = result["labels_3d"].detach().cpu().numpy()
        # RCooper evaluates one merged vehicle foreground class.  The public
        # configs use score_threshold=0.20 and max_num=100.
        boxes, scores = _select_predictions(
            boxes, scores, labels, score_threshold, max_detections
        )
        prediction_frames.append((boxes, scores))
        gt_boxes, gt_labels = dataset.get_gt(dataset.infos[index], cams)
        gt_keep = gt_labels.detach().cpu().numpy() == 0
        gt_frames.append(gt_boxes.detach().cpu().numpy()[gt_keep])
    metrics = evaluate_arrays(prediction_frames, gt_frames)
    reported_metrics = {
        key: value for key, value in metrics.items()
        if key.startswith("rcooper_official/")
        or key.startswith("rcooper_global/")
    }
    message = (
        f"RCooper official protocol (score>={score_threshold:.2f}, "
        f"max/frame={max_detections}): "
        + ", ".join(
            f"{key}={100.0 * value:.3f}"
            for key, value in reported_metrics.items()
        )
    )
    print(message)
    if logger is not None:
        logger.info(message)
    result_root = getattr(dataset, "result_root", None)
    if result_root:
        metrics_path = Path(result_root) / "rcooper_metrics.json"
        with metrics_path.open("w", encoding="utf-8") as stream:
            json.dump(
                {key: float(value) for key, value in metrics.items()},
                stream,
                indent=2,
                ensure_ascii=False,
            )
        protocol_path = Path(result_root) / "rcooper_protocol.json"
        with protocol_path.open("w", encoding="utf-8") as stream:
            json.dump(
                {
                    "primary_metric_prefix": "rcooper_official/",
                    "iou_thresholds": list(IOU_THRESHOLDS),
                    "score_threshold": score_threshold,
                    "max_detections_per_frame": max_detections,
                    "ap": "VOC-2010 integral AP",
                    "ordering": "score sort within frame, concatenate frames",
                    "global_score_sorted_metrics_are_diagnostic_only": True,
                },
                stream,
                indent=2,
                ensure_ascii=False,
            )
        export_message = (
            f"RCooper KITTI predictions: {exported_frames} frame files "
            f"written to {prediction_dir}; metrics written to {metrics_path}"
        )
        print(export_message)
        if logger is not None:
            logger.info(export_message)
    return metrics
