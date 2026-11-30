Region-Adaptive BEV Decoding for Roadside Multimodal 3D Object Detection

OAR-BEV is a camera–LiDAR 3D object detector for roadside perception, built on BEVFusion. This repository supports training and evaluation on DAIR-V2X-I and RCooper.
🔭 Overview

OAR-BEV combines multimodal observation-guided regional priority modeling with global–local BEV decoding. A lightweight global branch maintains full-scene representations, while a local branch refines selected regions with neighboring context and writes the core features back to the unified BEV representation.

🧩 Method

Component	Implementation
Detector	mmdet3d/models/fusion_models/bevfusion.py
Regional priority and global–local decoding	mmdet3d/models/fusion_models/adaptive_bev.py
Regional supervision	mmdet3d/models/fusion_models/roadside_utility_targets.py
Camera observation encoding	mmdet3d/models/vtransforms/lss.py
Observation statistics	mmdet3d/models/roadside_uncertainty.py
Detection head	mmdet3d/models/heads/bbox/centerpoint.py


🛠️ Installation

Use a compatible BEVFusion environment with PyTorch, CUDA, MMCV, MMDetection, and Torchpack.
git clone https://github.com/Yuzx3/OAR-BEV.git
cd OAR-BEV

conda activate bevfusion

python setup.py develop

All commands below are executed from the repository root.

📦 Data Preparation

DAIR-V2X-I
Prepare the infrastructure-side images, point clouds, calibration files, annotation info files, and KITTI-format ground-truth labels. Configure the corresponding paths through dataset_root, dataset_kitti_root, and ann_file.
RCooper
Prepare the converted dataset with the following structure:
<rcooper_root>/
├── rcooper_infos_train.pkl
├── rcooper_infos_val.pkl
└── training/
    ├── velodyne/
    ├── calib/
    └── image_2/
RCooper evaluation uses ground-truth annotations stored in ann_infos and the preprocessed vehicle class object_classes: [car].
Configuration
Set eval_protocol under data.train.dataset, data.val.dataset, and data.test.dataset:

# DAIR-V2X-I

eval_protocol: dair_kitti

# RCooper

# eval_protocol: rcooper

Specify the experiment configuration and checkpoint paths:
DAIR_CONFIG=/path/to/dair/configs.yaml

DAIR_CHECKPOINT=/path/to/dair/checkpoint.pth

RCOOPER_CONFIG=/path/to/rcooper/configs.yaml

RCOOPER_CHECKPOINT=/path/to/rcooper/checkpoint.pth

🚀 Training

DAIR-V2X-I

CUDA_VISIBLE_DEVICES=0 torchpack dist-run -np 1 python scripts/train.py \
  "$DAIR_CONFIG" \
  --run-dir runs/oarbev_dair \
  --eval-interval 1 \
  --keep-best 3 \
  --best-metric dair/3d_mAP_moderate_loose \
  --best-rule greater
  
RCooper

CUDA_VISIBLE_DEVICES=0 torchpack dist-run -np 1 python scripts/train.py \
  "$RCOOPER_CONFIG" \
  --run-dir runs/oarbev_rcooper \
  --eval-interval 1 \
  --keep-best 3 \
  --best-metric rcooper/AP@0.5 \
  --best-rule greater
  
For multi-GPU training, adjust CUDA_VISIBLE_DEVICES and -np accordingly. Training schedules, batch size, and optimization settings are specified in the configuration.
📈 Evaluation
DAIR-V2X-I
CUDA_VISIBLE_DEVICES=0 python scripts/test_roadside.py \
  "$DAIR_CONFIG" "$DAIR_CHECKPOINT" \
  --protocol dair_kitti \
  --split val \
  --dair-score-threshold 0.45 \
  --workers 2 \
  --output outputs/dair_val
Evaluation reports KITTI R40 AP at Easy, Moderate, and Hard difficulty levels.
Protocol	Car IoU	Pedestrian IoU	Cyclist IoU
Loose	0.50	0.25	0.25
Strict	0.70	0.50	0.50


The metric dair/3d_mAP_moderate_loose denotes the mean Moderate 3D AP across the three classes under the loose protocol.
RCooper
CUDA_VISIBLE_DEVICES=0 python scripts/test_roadside.py \
  "$RCOOPER_CONFIG" "$RCOOPER_CHECKPOINT" \
  --protocol rcooper \
  --split val \
  --workers 2 \
  --output outputs/rcooper_val
  
The included evaluator reports AP using rotated BEV IoU at thresholds of 0.3, 0.5, and 0.7. Predictions are filtered at a score threshold of 0.20, with up to 100 detections per frame.
Output

outputs/<experiment>/
├── resolved_config.yaml
├── run_protocol.json
├── results.pkl
├── metrics.json
└── data/

Evaluation uses batch size 1 without PTQ. Use a new or empty output directory for each run.

🙏 Acknowledgements
This project builds on BEVFusion, MMDetection3D, MMCV, and Torchpack, and uses the DAIR-V2X and RCooper datasets. We thank the authors and maintainers for their contributions.
📝 Citation
To reference this repository:
@misc{oarbev,
  title        = {Region-Adaptive BEV Decoding for Roadside Multimodal 3D Object Detection},
  howpublished = {\url{https://github.com/Yuzx3/OAR-BEV}}
}
📄 License
Third-party source files retain their original copyright and license notices. See the corresponding source headers and SOURCE_NOTES.md for provenance information.
