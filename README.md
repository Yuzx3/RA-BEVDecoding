# OAR-BEV：DAIR-V2X-I / RCooper 训练、测试与评测

本工程在BEVFusion代码基础上实现路侧相机–LiDAR融合三维目标检测，并包含多模态观测状态、区域优先级、全局–局部解码及定位质量分支。部分历史代码仍使用GeoBudget-BEV命名。

本README对应 `bev.zip` 及其 **DAIR_RCooper_Integration** 整合包。整合后的两个数据集共用网络和普通测试入口，分别使用各自评测器，不再通过替换dataset文件切换数据集。

> 状态说明：本地已完成接口检查与CPU单元测试，尚未在服务器上完成真实数据、权重和GPU推理回归。整合包没有修改框长宽、偏航角、模型结构或训练超参数，也不是独立完整工程，需安装到原项目中。

## 1. 项目结构

```text
bevfusion/
├── configs/                         # 层级式实验配置
├── scripts/
│   ├── train.py                     # 训练与周期验证
│   ├── test_roadside.py              # 新增：单卡非量化测试/重评估
│   └── ptq_v2xfusion.py              # 原PTQ/稀疏测试入口
├── mmdet3d/
│   ├── datasets/
│   │   ├── builder.py               # 配置 → 数据集实例
│   │   └── v2x_dataset.py           # 统一数据读取与collate_fn
│   └── models/
│       ├── fusion_models/
│       │   ├── bevfusion.py         # 网络总装与前向
│       │   ├── adaptive_bev.py      # 区域评分、Top-K、粗细解码、Halo、写回
│       │   └── roadside_utility_targets.py  # 区域监督
│       ├── roadside_uncertainty.py # LiDAR观测状态
│       ├── vtransforms/             # 相机BEV变换及相关观测状态
│       └── heads/bbox/
│           ├── centerpoint.py       # 中心式检测头
│           └── quality_utils.py     # 定位质量相关工具
├── evaluators/
│   ├── roadside_protocol.py         # 新增：协议与帧对齐检查
│   ├── det_evaluators.py            # DAIR评测组织
│   ├── result2kitti.py              # DAIR预测转换与指标返回
│   ├── kitti_utils/                 # KITTI R40实现
│   └── rcooper_eval.py              # RCooper独立BEV评测
├── roadside_integration/             # 整合包解压位置
├── runs/                            # 训练产物，由运行生成
└── outputs/                         # 测试产物，由运行生成
```

`evaluators-croop/`、`v2x_dataset-rcoop.py`及copy文件属于历史备份，整合流程不使用它们。无需删除，但不要继续将它们覆盖到主文件。

## 2. 环境与整合包安装

沿用服务器上已经能够运行原工程的Linux、PyTorch、MMCV、MMDetection3D、Torchpack及CUDA扩展环境。此次整理未提供一套重新验证过的依赖版本锁定文件，不建议直接升级依赖。

```bash
conda activate bevfusion
cd /root/data1/bevfusion
```

将整合ZIP解压，使安装器位于 `/root/data1/bevfusion/roadside_integration/install.py`，然后执行：

```bash
# 仅检查目标文件版本，不覆盖
python roadside_integration/install.py --repo /root/data1/bevfusion

# 测试包内接口与指标逻辑，不运行真实模型
python roadside_integration/test_integration.py

# 确认检查通过后安装
python roadside_integration/install.py --repo /root/data1/bevfusion --apply
```

安装器先核验源文件哈希，再将被替换文件备份到 `integration_backup_时间戳/`。若发现未识别的服务器修改，会停止而不是强行覆盖。旧模型和权重不改动。

## 3. 数据与配置

使用与权重对应的完整实验配置；不要将DAIR配置直接用于RCooper。读取层级YAML时需保留父级配置，单独复制叶子 `default.yaml` 可能缺少backbone等字段。

### 3.1 DAIR-V2X-I

当前加载/转换流程需要：

- infos PKL：相机、点云、标注及sample_token等信息；
- PKL引用的图像与点云文件；
- 数据根目录下 `calib/camera_intrinsic/<id>.json`；
- 数据根目录下 `calib/virtuallidar_to_camera/<id>.json`；
- `dataset_kitti_root` 指向的KITTI格式GT TXT目录。

### 3.2 RCooper

当前转换数据的常见结构为：

```text
<dataset_root>/
├── rcooper_infos_train.pkl
├── rcooper_infos_val.pkl
└── training/
    ├── velodyne/<converted_id>.bin
    ├── calib/<converted_id>.txt
    └── image_2/<converted_id>_ego.jpg、<converted_id>_peer.jpg
```

实际文件以PKL记录为准。RCooper评测直接使用PKL中的 `ann_infos`，不依赖DAIR风格的GT TXT。
复合sample_token的末段不一定等于转换后的点云文件ID，不能用截取token代替PKL中的文件映射。

当前RCooper评测器要求预处理后的单一车辆类别 `object_classes: [car]`，并不在评测时自动合并多类别GT。

### 3.3 协议字段的位置

在完整配置的 `data.train.dataset`、`data.val.dataset`、`data.test.dataset` 中明确设置：

```yaml
eval_protocol: dair_kitti  # DAIR
# eval_protocol: rcooper  # RCooper
```

路径、相机、类别等字段仍放在相应的dataset配置内：

```yaml
data:
  val:
    type: V2XDataset
    dataset:
      eval_protocol: dair_kitti
      # 保留实际配置中的dataset_root、dataset_kitti_root、ann_file、
      # result_root、object_classes、cams及其余必需字段
```

以上为字段位置说明，不是可直接训练的完整配置。相机数量和名称必须与PKL及已训练模型一致。

## 4. 训练

以下路径沿用已有实验记录，文件存在性需在服务器确认。`runs/*/configs.yaml` 和权重没有包含在原始代码压缩包中。

### 4.1 DAIR：两张GPU

```bash
CUDA_VISIBLE_DEVICES=0,1 torchpack dist-run -np 2 python scripts/train.py \
  /root/data1/bevfusion/runs/disanciyouhua/configs.yaml \
  --run-dir runs/dair_new_run \
  --eval-interval 1 \
  --keep-best 3 \
  --best-metric dair/3d_mAP_moderate_loose \
  --best-rule greater
```

### 4.2 RCooper：两张GPU

```bash
CUDA_VISIBLE_DEVICES=0,1 torchpack dist-run -np 2 python scripts/train.py \
  /root/data1/bevfusion/runs/Rcoop-pure-BEVFusion/configs.yaml \
  --run-dir runs/rcooper_new_run \
  --eval-interval 1 \
  --keep-best 3 \
  --best-metric rcooper/AP@0.5 \
  --best-rule greater
```

单卡时将 `CUDA_VISIBLE_DEVICES=0,1` 改为 `CUDA_VISIBLE_DEVICES=0`，将 `-np 2` 改为 `-np 1`。相同每卡batch下，总batch会随GPU数量改变，不能默认两种训练设置完全等价。

训练前检查：

- `load_from`：是否加载初始化/微调权重；
- `resume_from`：是否恢复训练状态；
- 总epoch、每卡batch、学习率、seed、类别顺序及验证集；
- 三个split的 `eval_protocol` 和输出路径。

上面的命令不保证“从头训练”：训练方式取决于实际配置。不要复用旧训练目录。
`--keep-best 3`控制候选checkpoint保留，训练hook会按规则移除未入选权重；应保留重要实验备份。

## 5. 测试前检查

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/test_roadside.py \
  /root/data1/bevfusion/runs/disanciyouhua/configs.yaml \
  --protocol dair_kitti --check-only \
  --output outputs/dair_preflight_01

CUDA_VISIBLE_DEVICES=0 python scripts/test_roadside.py \
  /root/data1/bevfusion/runs/Rcoop-pure-BEVFusion/configs.yaml \
  --protocol rcooper --check-only \
  --output outputs/rcooper_preflight_01
```

检查包括PKL、token唯一性、图像/点云/标定和DAIR GT路径。该步骤不验证真实前向、标定数值或检测精度。
所有命令均需新的空输出目录，预检查和正式测试也不要共用目录。

## 6. 单卡测试与评测

### 6.1 DAIR

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/test_roadside.py \
  /root/data1/bevfusion/runs/disanciyouhua/configs.yaml \
  /root/data1/bevfusion/runs/disanciyouhua/epoch_30.pth \
  --protocol dair_kitti \
  --dair-score-threshold 0.45 \
  --workers 2 \
  --output outputs/dair_test_01
```

此处显式指定0.45，是为了复现原转换器写死的导出阈值，不代表推荐的统一基准阈值。若研究更低阈值，应另开实验，并保证对比方法口径一致。

### 6.2 RCooper

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/test_roadside.py \
  /root/data1/bevfusion/runs/Rcoop-pure-BEVFusion/configs.yaml \
  /root/data1/bevfusion/runs/Rcoop-pure-BEVFusion/epoch_100.pth \
  --protocol rcooper \
  --workers 2 \
  --output outputs/rcooper_test_01
```

将checkpoint路径替换为实际存在、与配置对应的权重。当前RCooper评测固定score>=0.20、最多100个预测/帧。

### 6.3 常用参数

| 参数 | 含义 |
|---|---|
| `--protocol dair_kitti/rcooper` | 必选，明确指定评测流程 |
| `--split test/val` | 选择配置中的数据集节点，默认test |
| `--precision config` | 默认，按配置是否有fp16项决定精度 |
| `--precision fp32/fp16` | 显式指定推理精度 |
| `--workers 2` | 数据加载worker数量 |
| `--seed 0` | 随机种子 |
| `--no-export-kitti` | 仅RCooper：不导出预测TXT；仍需加载器使用的标定 |

新入口固定batch=1，不执行PTQ，不测FPS/延迟。它输出的AP不能与不同精度或量化设置下的AP直接混为一组。

## 7. 仅重新评测已有预测

```bash
python scripts/test_roadside.py \
  /root/data1/bevfusion/runs/disanciyouhua/configs.yaml \
  --protocol dair_kitti \
  --dair-score-threshold 0.45 \
  --predictions outputs/dair_test_01/results.pkl \
  --output outputs/dair_reeval_01
```

RCooper使用对应配置和 `--protocol rcooper`，不要携带DAIR阈值选项。
预测必须为本项目的结果列表，带 `metas.token`，并与当前验证集逐帧同序。只加载可信PKL及权重。
该模式不运行模型，但仍依赖原工程环境；新命令中的precision设置不会改变已有预测的真实推理精度，应以原推理记录为准。

## 8. 输出文件

```text
outputs/<run>/
├── resolved_config.yaml       # 实际解析配置
├── run_protocol.json          # 协议、类别、帧数、路径和运行设置
├── results.pkl                # 完整模型预测列表，仅前向测试生成
├── metrics.json               # 指标字典
├── results_nusc.json           # DAIR转换中间结果
├── data/*.txt                 # KITTI格式预测
└── ...                        # 协议专用报告
```

RCooper另有 `rcooper_metrics.json`、`rcooper_protocol.json`，启用TXT导出时还有预测manifest。
`results.pkl`保存的是模型已完成其自身解码/筛选后的输出，不是检测头的原始logits。

## 9. 指标说明：务必区分口径

### 9.1 DAIR

使用当前工程的KITTI R40实现，返回2D、BEV、3D以及Easy/Moderate/Hard结果。数值单位为百分数。

| 3D评测组 | Car IoU | Pedestrian IoU | Cyclist IoU |
|---|---:|---:|---:|
| strict | 0.7 | 0.5 | 0.5 |
| loose | 0.5 | 0.25 | 0.25 |

论文若使用Vehicle0.5、Pedestrian0.25、Cyclist0.25，应对应loose列，并确认Vehicle类别映射与实验一致。

| 指标键 | 实际含义 |
|---|---|
| `KITTI/Car_3D_moderate_loose` | Car，IoU0.5，Moderate 3D AP |
| `KITTI/Pedestrian_3D_moderate_loose` | Pedestrian，IoU0.25，Moderate 3D AP |
| `KITTI/Cyclist_3D_moderate_loose` | Cyclist，IoU0.25，Moderate 3D AP |
| `dair/3d_mAP_moderate_loose` | 上述三类的算术平均 |
| `dair/3d_mAP_moderate_strict` | 三类strict Moderate 3D AP的算术平均 |
| `dair/3d_mAP_moderate` | **历史兼容键，实际仍为Car strict Moderate AP，不是三类均值** |

原代码忽略DAIR配置中的导出阈值，固定使用 `score > 0.45`；整合版会让显式配置生效。因此迁移时要固定阈值，不能把阈值变化导致的差异当成模型提升。

### 9.2 RCooper

当前提供的评测器计算旋转 **BEV IoU**，不是体积3D IoU；阈值为0.3、0.5、0.7。

| 指标键 | 口径 |
|---|---|
| `rcooper/AP@0.5` | 历史兼容名称，帧内置信度排序后按数据集顺序拼接的AP |
| `rcooper_official/AP@0.5` | 与上一项相同的已有键名 |
| `rcooper_global/AP@0.5` | 全局置信度排序的诊断AP，与上述结果不可混用 |

RCooper返回[0,1]数值，打印时乘100；例如0.548表示54.8%。
“official”是继承的字段名，本次整合未与官方仓库固定版本完成等价验证。

## 10. 普通测试与PTQ的区别

- 普通浮点测试使用 `scripts/test_roadside.py`。
- PTQ/稀疏实验仍由原 `scripts/ptq_v2xfusion.py` 管理，需另外验证相关依赖与模型兼容性。
- 原脚本中的 `--mode dense`不等于关闭PTQ；没有 `--skip-ptq`时仍会插入量化模块并校准。
- 即使跳过PTQ，原脚本仍构建训练集；新普通测试入口不构建训练集。

参数量、卷积MACs、纯解码延迟、模型前向延迟和包含数据加载的吞吐率属于不同统计范围，论文和日志必须注明，不能相互替代。

## 11. 常见问题

| 现象 | 检查方法 |
|---|---|
| 找不到 `evaluators.rcooper_eval` | 确认已应用整合包，文件在主evaluators目录，而非仅在evaluators-croop |
| 安装器提示未知本地修改 | 先比较服务器源码与包内changes.diff，不要强制覆盖 |
| checkpoint加载失败 | 检查网络配置、类别顺序、baseline/自适应分支是否匹配；不要用strict=False掩盖 |
| 缺少backbone配置 | 使用完整实验配置，或保留Torchpack递归配置的完整父级目录 |
| 输出目录非空 | 换一个新目录，避免混合不同实验预测 |
| 预测/GT token不匹配 | 检查split、数据顺序、CBGS及预测缓存来源，不要只截断数组凑帧数 |
| DAIR AP与旧结果不同 | 对齐权重、精度、score阈值、NMS以及strict/loose口径 |
| RCooper的AP显示0.x | JSON采用比例，转为百分比需乘100 |
| 目标框长宽或方向可疑 | 核验原始GT、标定、角点投影与yaw约定，不要单独交换一处尺寸 |

## 12. 已验证范围与待核验项

已完成：10项CPU单元测试、50帧构造数据上的RCooper原算法/整合算法一致性比较、安装器预检查/备份/重复安装检查。

尚未完成：真实数据GPU回归、历史论文指标逐项溯源、官方RCooper协议等价验证。
DAIR导出中的尺寸顺序与yaw约定、多相机分支的投影矩阵仍需结合真实帧检查；此次未擅自更改。
V2X-Real评测分支不在本整合版的支持范围内。

详细修改参见整合包内 `changes.diff`、`validation.json`、`README_CN.md`及 `代码梳理.md`。
源码版权与许可证沿用原文件声明；本README不新增实验结果或性能保证。
