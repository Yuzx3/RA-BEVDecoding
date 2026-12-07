# Region-Adaptive BEV Decoding for Roadside Multimodal 3D Object Detection

Camera-LiDAR 3D object detection with observation-guided region priorities and global-local BEV decoding.

## Configurations

This package contains exactly two standalone configuration files.

| Dataset | Configuration | Fused BEV | Region size | Top-K |
| --- | --- | --- | --- | --- |
| DAIR-V2X-I | [configs/dair.yaml](configs/dair.yaml) | 128 x 128 | 8 x 8 | 48 |
| RCooper | [configs/rcooper.yaml](configs/rcooper.yaml) | 200 x 200 | 10 x 10 | 75 |

Both configurations enable observation encoding, regional supervision, Halo context, global-local decoding, and quality calibration. The release recipe uses 60 epochs, AdamW, and cosine learning-rate scheduling. It is not an archived configuration of the reported paper runs.

## Installation

Use the existing Linux BEVFusion environment with compatible PyTorch, CUDA, MMCV 1.x, MMDetection 2.x, Torchpack, and dataset dependencies.

```bash
conda activate bevfusion
python setup.py develop
python scripts/check_release.py
```

The image backbone uses ImageNet-pretrained ResNet-34. For offline training, replace its checkpoint URL with a trusted local file.

## Data Preparation

Edit the paths and source-image dimensions at the top of the corresponding YAML.

### DAIR-V2X-I

```text
data/dair-v2x-i/
├── dair_12hz_infos_train.pkl
├── dair_12hz_infos_val.pkl
├── image/
├── velodyne/
└── calib/
    ├── camera_intrinsic/
    └── virtuallidar_to_camera/

data/dair-v2x-i-kitti/training/label_2/
```

Image and point-cloud filenames are read from the info files. Keep the original converted class order; evaluation maps predictions to the DAIR categories.

### RCooper

```text
data/rcooper/
├── rcooper_infos_train.pkl
├── rcooper_infos_val.pkl
└── training/
    ├── image_2/
    ├── velodyne/
    └── calib/
```

Use converted info files with calibration, camera metadata, and ground truth in `ann_infos`. The evaluator expects a premerged `car` class (`vehicle.car` in the source annotation schema). Node fusion is a preprocessing choice, not performed by these configurations.

For Intersection and Corridor, point the same RCooper configuration to each scenario's own root and info files, and use separate run directories. Do not mix the two scenarios when reporting separate results.

The default `test` entry points to the labeled validation split. Replace `test_ann_file` only if a distinct labeled test split is available.

## Training

### DAIR-V2X-I

```bash
CUDA_VISIBLE_DEVICES=0 torchpack dist-run -np 1 python scripts/train.py \
  configs/dair.yaml --run-dir runs/dair
```

### RCooper

```bash
CUDA_VISIBLE_DEVICES=0 torchpack dist-run -np 1 python scripts/train.py \
  configs/rcooper.yaml --run-dir runs/rcooper
```

The training entry reads the evaluation interval and best-checkpoint metric from the selected configuration. Adjust `data.samples_per_gpu` if GPU memory is insufficient.

By default, validation runs every 5 epochs and retains the best 3 evaluated epoch checkpoints. Other ranked epoch checkpoints are removed; `latest.pth` points to the best retained checkpoint.

## Evaluation

### DAIR-V2X-I

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/test_roadside.py \
  configs/dair.yaml runs/dair/epoch_60.pth \
  --protocol dair_kitti --split val --precision fp32 \
  --workers 2 --output outputs/dair_val
```

Reports KITTI R40 AP for Easy, Moderate, and Hard.

| Protocol | Vehicle IoU | Pedestrian IoU | Cyclist IoU |
| --- | --- | --- | --- |
| Loose | 0.50 | 0.25 | 0.25 |
| Strict | 0.70 | 0.50 | 0.50 |

### RCooper

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/test_roadside.py \
  configs/rcooper.yaml runs/rcooper/epoch_60.pth \
  --protocol rcooper --split val --precision fp32 \
  --workers 2 --output outputs/rcooper_val
```

The supplied RCooper evaluator uses rotated **BEV IoU**, not volumetric 3D IoU, at thresholds 0.3/0.5/0.7. It preserves the existing frame-concatenated AP and also reports a globally score-sorted diagnostic. Scores below 0.20 are filtered and at most 100 detections are retained per frame.

Replace `epoch_60.pth` with an existing retained checkpoint; top-K checkpoint retention may remove the last epoch. Always use a new output directory.

## Validation

```bash
# Configuration consistency and Python syntax
python scripts/check_release.py

# Synthetic decoder forward/backward and core write-back checks
python scripts/check_release.py --smoke-decoder

# Full model construction in the installed BEVFusion environment
python scripts/check_release.py --build-model

# Real dataset paths and protocol preflight; no checkpoint required
python scripts/test_roadside.py configs/dair.yaml \
  --protocol dair_kitti --split val --check-only --output outputs/check_dair
python scripts/test_roadside.py configs/rcooper.yaml \
  --protocol rcooper --split val --check-only --output outputs/check_rcooper
```

No weights or datasets are bundled. Static checks and synthetic decoder tests do not verify real-data AP, latency, or paper reproducibility. See [RELEASE_NOTES.md](RELEASE_NOTES.md) for configuration provenance.

## Acknowledgements

This project builds on BEVFusion, MMDetection3D, MMCV, and Torchpack, and uses the DAIR-V2X and RCooper datasets.
