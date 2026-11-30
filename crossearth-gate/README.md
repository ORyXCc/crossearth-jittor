# CrossEarth-Gate

在仓库根目录运行。以域适应（DA）的 Potsdam RGB → Vaihingen 为例。[安装](../README.md#install) · [数据准备](../docs/data.md) · [全部权重](../docs/weights.md#crossearth-gate)

```bash
hf download OryXcc/CrossEarth-Jittor gate/pr2vi.pth --local-dir checkpoints
hf download OryXcc/Earth-Adapter-Jittor dinov2_earth_patch16.pth --local-dir earth-adapter/checkpoints
```

## 单图推理

```bash
python -m crossearth-gate.predict --checkpoint checkpoints/gate/pr2vi.pth \
  --backbone earth-adapter/checkpoints/dinov2_earth_patch16.pth \
  --image data/Geo_dataset/vaihingen/img_dir/val/area10_0_2045_512_2557.png \
  --output work_dirs/gate_pr2vi.png
```

## 评测

```bash
python -m crossearth-gate.evaluate --checkpoint checkpoints/gate/pr2vi.pth \
  --backbone earth-adapter/checkpoints/dinov2_earth_patch16.pth \
  --config crossearth-gate/configs/DA/pr2vi.json --data-root data/Geo_dataset \
  --output work_dirs/gate_pr2vi.json
```

| DA 方向 | 权重 | 配置 |
| --- | --- | --- |
| Potsdam RGB → Vaihingen | `pr2vi.pth` | [pr2vi.json](configs/DA/pr2vi.json) |
| Vaihingen → Potsdam RGB | `vi2pr.pth` | [vi2pr.json](configs/DA/vi2pr.json) |
| Rural → Urban | `r2u.pth` | [r2u.json](configs/DA/r2u.json) |
| Urban → Rural | `u2r.pth` | [u2r.json](configs/DA/u2r.json) |

## 训练

### 准备数据

Potsdam RGB → Vaihingen IRRG 是域适应任务。训练同时使用 Potsdam 源域图块和 Vaihingen 目标域训练图块。目标域训练标签用于选择裁剪区域，目标域监督来自 EMA 教师生成的伪标签。以下命令均在仓库根目录运行。

```text
data/Geo_dataset/
├── potsdamRGB/
│   ├── img_dir/train/     # 3,456 张源域影像
│   └── ann_dir/train/     # 同名源域标签
└── vaihingen/
    ├── img_dir/train/     # 344 张目标域训练影像
    ├── ann_dir/train/     # 用于裁剪的同名标签
    ├── img_dir/val/       # 398 张目标域验证影像
    └── ann_dir/val/       # 同名保留边界标签
```

使用 512×512 PNG 图块。单通道标签 1–6 对应六个类别，0 和 255 忽略。[数据准备](../docs/data.md#训练数据)

### 配置训练

默认训练配置为 `crossearth-gate/configs/DA/pr2vi_train.json`。自定义实验时，复制该 JSON，并在训练和测试时使用同一份配置。

| 配置字段 | 用法 |
| --- | --- |
| `train`、`target`、顶层的 `images`、`masks`、`tiles` | 分别设置源域训练、目标域训练和目标域验证的影像目录、标签目录与图块数。路径相对于 `--data-root`。 |
| `train.batch_size`、`train.micro_batch_size` | 默认每次更新用 2 对源域和目标域图块，单次前后向处理 1 张。AdamW 初始学习率由 `train.optimizer.lr` 设置，默认为 0.0001。 |
| `train.max_updates`、`train.val_interval_updates` | 默认更新参数 20,000 次，每 2,000 次更新验证并保存。每完成 2,000 次更新，另用 50 个批次做 Fisher 统计，全程共 20,500 次迭代。 |
| `train.fisher`、`train.dacs` | 分别控制适配组件的筛选，以及 EMA 教师与类别混合。 |

### 启动训练

安装训练依赖并下载共享的 DINOv2-L/16 骨干。使用 `--backbone` 指定骨干文件。

```bash
python -m pip install -r requirements-train.txt
hf download OryXcc/Earth-Adapter-Jittor dinov2_earth_patch16.pth --local-dir earth-adapter/checkpoints
python -m crossearth-gate.train --config crossearth-gate/configs/DA/pr2vi_train.json \
  --data-root data/Geo_dataset --backbone earth-adapter/checkpoints/dinov2_earth_patch16.pth \
  --work-dir work_dirs/gate_pr2vi
```

训练日志写入工作目录的 `metrics.jsonl`。中断后，在相同训练命令末尾加 `--resume`，从 `latest.pkl` 恢复学生、教师、优化器和 Fisher 统计状态。

### 测试训练权重

使用训练时的共享骨干和最后保存的学生权重 `gate_pr2vi.pkl`，在全部 398 张 Vaihingen 验证图块上计算六类 IoU 和 mIoU。评测最佳权重时，改用 `best_gate_pr2vi.pkl`。

```bash
python -m crossearth-gate.evaluate --config crossearth-gate/configs/DA/pr2vi_train.json \
  --data-root data/Geo_dataset --backbone earth-adapter/checkpoints/dinov2_earth_patch16.pth \
  --checkpoint work_dirs/gate_pr2vi/gate_pr2vi.pkl --output work_dirs/gate_pr2vi/test.json
```
