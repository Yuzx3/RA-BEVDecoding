"""Shared validation, not a shared metric: DAIR and RCooper remain distinct."""
from pathlib import Path


def normalize_protocol(value):
    value = str(value or "dair_kitti").strip().lower()
    if value not in ("dair_kitti", "rcooper", "v2x_real"):
        raise ValueError("Unknown evaluation protocol: {!r}".format(value))
    return value


def validate_results(dataset, results):
    if dataset.is_train or dataset.use_cbgs:
        raise ValueError("Evaluation requires is_train=False and use_cbgs=False")
    if len(results) != len(dataset.infos):
        raise ValueError("Predictions/infos count mismatch: {} vs {}".format(
            len(results), len(dataset.infos)))
    seen = set()
    for index, (result, info) in enumerate(zip(results, dataset.infos)):
        token = str(info["sample_token"])
        if token in seen:
            raise ValueError("Duplicate sample_token: " + token)
        seen.add(token)
        actual = result.get("metas", {}).get("token")
        if actual is None or str(actual) != token:
            raise ValueError("Result order/token mismatch at index {}: {} != {}".format(
                index, actual, token))
        for key in ("boxes_3d", "scores_3d", "labels_3d"):
            if key not in result:
                raise KeyError("Missing result key: " + key)
        if not (len(result["boxes_3d"]) == len(result["scores_3d"]) ==
                len(result["labels_3d"])):
            raise ValueError("Box/score/label counts differ at " + token)


def dair_sample_ids(tokens):
    ids = []
    for token in tokens:
        stem = Path(str(token).replace("\\", "/")).stem
        if not stem.isdigit():
            raise ValueError("DAIR requires numeric image filenames: " + str(token))
        ids.append(int(stem))
    if len(ids) != len(set(ids)):
        raise ValueError("DAIR token basenames collide; refusing to overwrite frame labels")
    return ids


def augment_dair_metrics(ret_dict, current_classes):
    """Expose class/threshold metrics without changing KITTI matching or AP."""
    metrics = {key: float(value) for key, value in ret_dict.items()}
    # Preserve the historical (misnamed) key for old checkpoint hooks.
    metrics["dair/3d_mAP_moderate"] = metrics["KITTI/Car_3D_moderate_strict"]
    for difficulty in ("easy", "moderate", "hard"):
        for mode in ("strict", "loose"):
            keys = ["KITTI/{}_3D_{}_{}".format(c, difficulty, mode)
                    for c in current_classes]
            if all(key in metrics for key in keys):
                metrics["dair/3d_mAP_{}_{}".format(difficulty, mode)] = (
                    sum(metrics[key] for key in keys) / len(keys))
    return metrics
