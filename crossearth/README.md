# CrossEarth

在仓库根目录运行。以 LoveDA Rural → Urban 为例。[安装](../README.md#install) · [数据准备](../docs/data.md) · [全部权重](../docs/weights.md#crossearth)

```bash
hf download OryXcc/CrossEarth-Jittor loveda_r2u.pth --local-dir checkpoints
```

## 单图推理

```bash
python -m crossearth.predict --checkpoint checkpoints/loveda_r2u.pth \
  --image data/LoveDA/Val/Urban/images_png/3514.png --output work_dirs/crossearth.png
```

## 评测

```bash
python -m crossearth.evaluate --checkpoint checkpoints/loveda_r2u.pth \
  --config crossearth/configs/loveda_r2u.json --data-root data/LoveDA/Val/Urban \
  --output work_dirs/loveda_r2u.json
```

| 方向 | 权重 | 配置 | 数据根 |
| --- | --- | --- | --- |
| Potsdam IRRG → Vaihingen | `potsdam_irrg.pth` | [ISPRS](configs/potsdam_irrg_to_vaihingen.json) | `data/Vaihingen` |
| Potsdam RGB → Vaihingen | `potsdam_rgb.pth` | [ISPRS](configs/potsdam_irrg_to_vaihingen.json) | `data/Vaihingen` |
| Rural → Urban | `loveda_r2u.pth` | [LoveDA R2U](configs/loveda_r2u.json) | `data/LoveDA/Val/Urban` |
| Urban → Rural | `loveda_u2r.pth` | [LoveDA U2R](configs/loveda_u2r.json) | `data/LoveDA/Val/Rural` |

## 训练

### 准备数据

Potsdam RGB → Vaihingen IRRG 是监督域泛化任务。使用 Potsdam RGB 的标注图块训练，在 Vaihingen IRRG 的去边界验证集上评测。以下命令均在仓库根目录运行。

```text
data/
├── Geo_dataset/potsdamRGB/
│   ├── img_dir/train/       # 3,456 张源域影像
│   └── ann_dir/train/       # 同名训练标签
└── Vaihingen/
    ├── img_dir/val/         # 398 张目标域影像
    └── ann_dir/val/         # 同名去边界标签
```

影像和标签均为 512×512 PNG。标签使用单通道类别 ID，1–6 对应六个类别，0 和 255 在训练和评测时忽略。[数据下载与预处理](../docs/data.md#训练数据)

### 配置训练

默认配置为 `crossearth/configs/DG/pr2vi_train.json`。使用上述目录结构时可直接运行。自定义实验时，复制该 JSON，修改所需字段，并将下方命令的 `--config` 指向新文件。

| 配置字段 | 用法 |
| --- | --- |
| `train.root`、`val.root` | 源域和验证集目录，相对于 `--data-root`。若只移动整个 `data/` 目录，修改 `--data-root` 即可。 |
| `images`、`masks`、`tiles` | 在 `train` 和 `val` 中分别设置影像子目录、标签子目录和图块数。 |
| `train.batch_size`、`train.optimizer.lr` | 默认单卡每张图更新一次，AdamW 初始学习率为 0.0001。 |
| `train.max_iters`、`train.val_interval`、`train.checkpoint_interval` | 默认训练 30,000 步，每 10,000 步验证并保存检查点。原配方的 PolyLR 终点为 `train.poly_end=40000`。 |

### 启动训练

安装训练依赖并下载 DINOv2-L/16 初始权重。训练时冻结骨干，更新 LoRAReins 和 Mask2Former。

```bash
python -m pip install -r requirements-train.txt
hf download OryXcc/Earth-Adapter-Jittor dinov2_earth_patch16.pth --local-dir earth-adapter/checkpoints
python -m crossearth.train --config crossearth/configs/DG/pr2vi_train.json \
  --data-root data --work-dir work_dirs/crossearth_pr2vi
```

训练损失和验证指标写入工作目录的 `metrics.jsonl`。中断后，使用相同配置和工作目录，在训练命令末尾加 `--resume` 即可从 `latest.pkl` 续训。

### 测试训练权重

使用训练时的配置和骨干加载 `final.pkl`，在全部 398 张 Vaihingen 图块上计算六类 IoU 和 mIoU。评测最佳检查点时，将 `final.pkl` 换为 `best.pkl`。

```bash
python -m crossearth.train --config crossearth/configs/DG/pr2vi_train.json \
  --data-root data --work-dir work_dirs/crossearth_pr2vi \
  --test work_dirs/crossearth_pr2vi/final.pkl \
  --output work_dirs/crossearth_pr2vi/test.json
```
