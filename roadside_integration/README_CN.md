# DAIR / RCooper 测试与评测整合版

## 1. 结论与适用范围

本包基于你提供的 `bev.zip` 整理，不是重新写一套网络。
统一的是测试入口、数据检查和结果保存；DAIR 与 RCooper 的数据格式、类别合并、IoU、AP算法保持独立。
不修改模型、训练超参数、长宽顺序、偏航角、Z中心、NMS，也不重新训练。
原始压缩包没有被修改。完整代码梳理见 `代码梳理.md`。

新增入口 `scripts/test_roadside.py` 仅用于普通单卡浮点模型测试，不执行PTQ，不加载训练集，不提供多卡测试或性能基准测试。
默认 `--precision config` 遵循实验配置中的fp16设置；可以显式用 `--precision fp32`。
已有量化/稀疏权重仍使用原工具，不能拿新入口的浮点结果冒充量化结果。

## 2. 安装：先检查，后应用，有备份

把本包解压到服务器，例如 `/root/data1/bevfusion/roadside_integration`。

```bash
cd /root/data1/bevfusion
python roadside_integration/install.py --repo /root/data1/bevfusion
python roadside_integration/test_integration.py
python roadside_integration/install.py --repo /root/data1/bevfusion --apply
```

第一条仅检查，不覆盖；第三条才安装。只安装overlay中列出的文件。
安装器先核验所有文件哈希：如果服务器版本不是压缩包中已识别的版本，将停止，不强制覆盖你的新修改。
原文件备份到仓库下 `integration_backup_时间戳/`，新增文件清单记在 `changed_files.json`。
重复安装同一版本不会再次修改。
旧的 `evaluators-croop`、`v2x_dataset-rcoop.py` 和copy文件不删除，但新流程不使用它们。

## 3. 先检查两套真实实验配置

本包没有虚构RCooper训练配置：压缩包并不包含README中提到的 `config-Rcoop-bevfusion.yaml` 和 `runs/*/configs.yaml`。
以下沿用你之前给出的服务器路径；若实际路径不同，应换成对应权重训练时保存的配置，不能用另一数据集配置凑。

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

预检查验证PKL加载、帧token唯一性、点云/图像/标定/DAIR标注文件路径；不等于已验证GPU推理，也不核验标定数值正确性。
RCooper必须使用已经完成车辆合并的 `object_classes: [car]`，不能将多类别列表强行改名后继续。

## 4. 单张3090普通测试

DAIR：

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/test_roadside.py \
  /root/data1/bevfusion/runs/disanciyouhua/configs.yaml \
  /root/data1/bevfusion/runs/disanciyouhua/epoch_30.pth \
  --protocol dair_kitti --workers 2 \
  --output outputs/dair_unified_01
```

RCooper（实际epoch若不同请替换）：

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/test_roadside.py \
  /root/data1/bevfusion/runs/Rcoop-pure-BEVFusion/configs.yaml \
  /root/data1/bevfusion/runs/Rcoop-pure-BEVFusion/epoch_100.pth \
  --protocol rcooper --workers 2 \
  --output outputs/rcooper_unified_01
```

每次使用新的空输出目录，防止混入上一次预测。输出包括：

- `resolved_config.yaml`：解析后的实际配置；
- `run_protocol.json`：类别、相机、帧数、阈值、精度及评测口径；
- `results.pkl`：未经过评测导出过滤的模型输出；
- `metrics.json`：全部返回指标；
- DAIR：`results_nusc.json`、`data/*.txt`和KITTI文字结果；
- RCooper：独立的metrics/protocol/manifest及可选KITTI预测TXT。

RCooper评测直接读取PKL中的GT，不需要DAIR风格的 `training/label_2` 真值TXT。
`--no-export-kitti`可关闭RCooper的预测TXT导出，AP不变；当前数据加载器仍需KITTI标定。

## 5. 只重评估已有预测，不重新前向

```bash
python scripts/test_roadside.py \
  /root/data1/bevfusion/runs/disanciyouhua/configs.yaml \
  --protocol dair_kitti \
  --predictions outputs/dair_unified_01/results.pkl \
  --output outputs/dair_reeval_01
```

仅支持与你的数据集逐帧同序、带 `metas.token` 的本项目结果列表。
长度正确但顺序不对会拒绝运行。只加载自己生成或来源可信的PKL/权重。
只重评估时仍需要原Linux环境，因为现有数据集模块依赖MMCV、CUDA扩展等。

## 6. 评测口径不能混用

### DAIR

- 继承原KITTI R40实现，返回2D、BEV、3D；Easy/Moderate/Hard；strict/loose。
- strict 3D阈值：Car 0.7、Pedestrian/Cyclist 0.5。
- loose 3D阈值：Car 0.5、Pedestrian/Cyclist 0.25，与你之前表格的阈值对应。
- 指标数值采用百分数，比如63.2，不是0.632。
- 默认保持原导出条件 `score > 0.45`；配置中的 `eval_score_threshold` 在整合版会真正生效。若配置中写了0.0，旧版实际上忽略过它，整合后结果可能改变！复现旧结果请显式加 `--dair-score-threshold 0.45`。
- 修改导出阈值可能改变AP，不能用改阈值后的结果直接替代历史表格而不注明。
- 模型头本身的预筛选/NMS同样影响候选集；降低导出阈值不能恢复已被检测头删除的框。
- `dair/3d_mAP_moderate`旧键保留兼容，**它仍是Car strict AP，不是三类平均**。
- 新增 `dair/3d_mAP_moderate_loose`、`dair/3d_mAP_moderate_strict`，两者才是真正三类平均值。
- 每次DAIR评测只读取本次token对应的TXT，不会将输出目录里的额外帧计入指标。

### RCooper

- 保留你提供的 `rcooper_eval.py` 匹配、过滤和积分逻辑，没有重新定义AP。
- 实际匹配调用 `rotated_bev_iou`，不使用Z/高度：是BEV AP，不是体积3D IoU AP。
- 一类车辆，阈值0.3/0.5/0.7，score>=0.20，每帧最多100框。
- `rcooper_official/AP@0.5`及兼容别名 `rcooper/AP@0.5`采用帧内排序、按数据集顺序拼接的现有算法。
- `rcooper_global/AP@0.5`采用全局置信度排序，是另一项结果，不可混用。
- 返回值是[0,1]；终端显示时乘100。拿到0.548是54.8%，不是0.548%。
- “official”只是原实现已有的键名；本次未与官方仓库固定版本逐项复核，不能据此声称已通过官方等价验证。

## 7. 训练期间评测

保持原 `scripts/train.py`，但在data.train/val/test各自的dataset内明确写同一个protocol：

```yaml
data:
  val:
    type: V2XDataset
    dataset:
      eval_protocol: dair_kitti  # RCooper改为rcooper
```

上面只是字段位置示例，不能覆盖你的完整配置。训练入口不会读取新测试脚本的CLI参数。
DAIR若要以三类loose Moderate均值选best，训练命令显式指定：

```bash
--best-metric dair/3d_mAP_moderate_loose --best-rule greater
```

RCooper使用：

```bash
--best-metric rcooper/AP@0.5 --best-rule greater
```

本包不改变默认训练best键，避免悄悄改变你已有实验的保留规则。更换选模指标也应在实验记录中注明。

## 8. 验证边界与回归要求

本地通过CPU单元测试：协议分流、帧顺序、DAIR类均值、样本ID冲突、RCooper过滤、BEV IoU、两种排序AP以及语法检查。
RCooper几何与AP核心函数相对源文件保持不变；详见validation报告。
未在你的3090/Linux环境加载真实数据和权重完成测试，不能保证无环境依赖问题，也未确认历史表格对应哪个版本。

建议迁移时先固定同一配置、权重、精度、导出阈值和预测PKL，比较新旧指标；不要一边换代码一边换网络或NMS。
两套数据分别通过检查后，再进行完整验证。
如果服务端原文件哈希不匹配，请发差异文件，不要绕过保护强行覆盖。
