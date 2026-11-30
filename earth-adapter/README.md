# Earth-Adapter

在仓库根目录运行。以域泛化（DG）的 Potsdam RGB → Vaihingen 为例。[安装](../README.md#install) · [数据准备](../docs/data.md) · [全部权重](../docs/weights.md#earth-adapter-及共享骨干)

```bash
hf download OryXcc/Earth-Adapter-Jittor dinov2_earth_patch16.pth dg_p2v.pth \
  --local-dir earth-adapter/checkpoints
```

## 单图推理

```bash
python -m earth-adapter.predict --config earth-adapter/configs/DG/dinov2/earth_adapter/pr2vi.json \
  --image data/Geo_dataset/vaihingen/img_dir/val/area10_0_2045_512_2557.png \
  --output work_dirs/earth_adapter_dg_pr2vi.png
```

## 评测

```bash
python -m earth-adapter.evaluate --config earth-adapter/configs/DG/dinov2/earth_adapter/pr2vi.json \
  --data-root data/Geo_dataset --output work_dirs/earth_adapter_dg_pr2vi.json
```

| 方向 | DA 配置与权重 | DG 配置与权重 |
| --- | --- | --- |
| Potsdam RGB → Vaihingen | [pr2vi.json](configs/DA/dinov2/earth_adapter/pr2vi.json) · `da_p2v.pth` | [pr2vi.json](configs/DG/dinov2/earth_adapter/pr2vi.json) · `dg_p2v.pth` |
| Vaihingen → Potsdam RGB | [vi2pr.json](configs/DA/dinov2/earth_adapter/vi2pr.json) · `da_v2p.pth` | [vi2pr.json](configs/DG/dinov2/earth_adapter/vi2pr.json) · `dg_v2p.pth` |
| Rural → Urban | [r2u.json](configs/DA/dinov2/earth_adapter/r2u.json) · `da_r2u.pth` | [r2u.json](configs/DG/dinov2/earth_adapter/r2u.json) · `dg_r2u.pth` |
| Urban → Rural | [u2r.json](configs/DA/dinov2/earth_adapter/u2r.json) · `da_u2r.pth` | [u2r.json](configs/DG/dinov2/earth_adapter/u2r.json) · `dg_u2r.pth` |

## 训练

### 准备数据

Potsdam RGB → Vaihingen IRRG 是域泛化任务。使用 Potsdam RGB 的标注图块训练，Vaihingen 仅用于验证。以下命令均在仓库根目录运行。

```text
data/Geo_dataset/
├── potsdamRGB/
│   ├── img_dir/train/     # 3,456 张源域影像
│   └── ann_dir/train/     # 同名训练标签
└── vaihingen/
    ├── img_dir/val/       # 398 张目标域验证影像
    └── ann_dir/val/       # 同名保留边界标签
```

使用 512×512 PNG 图块和 Geo_dataset 提供的保留边界验证标签。单通道标签 1–6 对应六个类别，0 和 255 忽略。[数据准备](../docs/data.md#训练数据)

### 配置训练

训练和测试共用 `earth-adapter/configs/DG/dinov2/earth_adapter/pr2vi.json`。自定义实验时，复制该 JSON，并将两条命令的 `--config` 指向新文件。

| 配置字段 | 用法 |
| --- | --- |
| `images`、`masks`、`tiles` | 在 `train` 中设置 Potsdam 训练划分，在 JSON 顶层设置 Vaihingen 验证划分。路径相对于 `--data-root`。 |
| `adapter` | `fft_layer` 指定启用频域适配器的骨干层，`dim` 指定适配器维度。 |
| `train.batch_size`、`train.micro_batch_size` | 默认分别为 4 和 1。单卡每次前后向处理 1 张图，累积 4 张后更新一次。AdamW 初始学习率 `train.optimizer.lr` 为 0.0001。 |
| `train.max_iters`、`train.val_interval`、`train.checkpoint_interval` | 默认更新 20,000 次，每 2,000 次更新验证并保存检查点。 |

### 启动训练

安装训练依赖并下载 DINOv2-L/16 骨干。训练冻结骨干，更新 Earth-Adapter 和 Mask2Former。`--checkpoint-dir` 指向存放骨干文件的目录。

```bash
python -m pip install -r requirements-train.txt
hf download OryXcc/Earth-Adapter-Jittor dinov2_earth_patch16.pth --local-dir earth-adapter/checkpoints
python -m earth-adapter.train --config earth-adapter/configs/DG/dinov2/earth_adapter/pr2vi.json \
  --data-root data/Geo_dataset --checkpoint-dir earth-adapter/checkpoints \
  --work-dir work_dirs/earth_adapter_dg_pr2vi
```

训练日志写入工作目录的 `metrics.jsonl`。中断后，使用相同配置、骨干和工作目录，在训练命令末尾加 `--resume` 即可从 `latest.pkl` 续训。

### 测试训练权重

使用 `--task-weights` 加载训练导出的适配器和分割头，配合同一骨干，在全部 398 张 Vaihingen 图块上计算六类 IoU 和 mIoU。`dg_p2v.pkl` 是最后保存的任务权重，最佳验证权重为 `best_dg_p2v.pkl`。

```bash
python -m earth-adapter.evaluate --config earth-adapter/configs/DG/dinov2/earth_adapter/pr2vi.json \
  --data-root data/Geo_dataset --checkpoint-dir earth-adapter/checkpoints \
  --task-weights work_dirs/earth_adapter_dg_pr2vi/dg_p2v.pkl \
  --output work_dirs/earth_adapter_dg_pr2vi/test.json
```
