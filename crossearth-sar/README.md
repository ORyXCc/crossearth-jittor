# CrossEarth-SAR-L

在仓库根目录运行。以 AIR-PolSAR-Seg-2.0 的 VV → Full 为例。[安装](../README.md#install) · [数据准备](../docs/data.md) · [全部权重](../docs/weights.md#crossearth-sar-l)

```bash
hf download OryXcc/CrossEarth-Jittor sar/vv2f.pth --local-dir checkpoints
```

## 单图推理

```bash
python -m crossearth-sar.predict --checkpoint checkpoints/sar/vv2f.pth \
  --image data/AIR-PolarSAR-Seg-2.0/testdata/val/image_RGB/3_patch_512_3328_512.tiff \
  --output work_dirs/sar_vv2f.png
```

## 评测

```bash
python -m crossearth-sar.evaluate --checkpoint checkpoints/sar/vv2f.pth \
  --config crossearth-sar/configs/sar_airpolsar_rgb.json \
  --data-root data/AIR-PolarSAR-Seg-2.0/testdata/val --output work_dirs/sar_vv2f.json
```

| 方向 | 权重 | 配置 | 输入目录 |
| --- | --- | --- | --- |
| VV → Full | `vv2f.pth` | [Full](configs/sar_airpolsar_rgb.json) | `image_RGB/` |
| Full → VV | `f2vv.pth` | [VV](configs/sar_airpolsar_vv.json) | `image_vv/` |
| HH → Full | `hh2f.pth` | [Full](configs/sar_airpolsar_rgb.json) | `image_RGB/` |
| Full → HH | `f2hh.pth` | [HH](configs/sar_airpolsar_hh.json) | `image_hh/` |

## 训练

### 准备数据

VV → Full 使用 AIR-PolSAR-Seg-2.0 的 VV 图块训练，在全极化图块上验证。以下命令均在仓库根目录运行。

```text
data/AIR-PolarSAR-Seg-2.0/
├── traindata/train/
│   ├── image_vv/       # 1,233 张 VV 训练图块
│   └── gt/             # 同名训练标签
└── testdata/val/
    ├── image_RGB/      # 309 张全极化验证图块
    └── gt/             # 同名验证标签
```

影像和标签均为 512×512 的 `.tiff` 文件。单通道标签 0–5 对应六个类别，255 忽略。配置中保持 `reduce_zero_label=false`。[数据准备](../docs/data.md#训练数据)

### 配置训练

默认配置为 `crossearth-sar/configs/DG/vv2f_train.json`。自定义实验时，复制该 JSON，并将训练和测试命令的 `--config` 指向新文件。

| 配置字段 | 用法 |
| --- | --- |
| `train.root`、`val.root` | 相对于 `--data-root` 指定训练和验证目录。两者各自的 `images`、`masks`、`tiles` 指定影像子目录、标签子目录和图块数。 |
| `backbone`、`cuda_managed` | `backbone` 指向转换后的 CPT 权重。单张 32 GB V100 使用默认的 `cuda_managed=true`。 |
| `train.batch_size`、`train.optimizer.lr` | 默认 batch size 为 2，AdamW 初始学习率为 0.0001。 |
| `train.max_iters`、`train.val_interval`、`train.checkpoint_interval` | 默认训练 40,000 步，每 5,000 步验证并保存检查点。 |

### 启动训练

首次训练先在独立转换环境中生成 `checkpoints/sar/cpt_model.pth`。然后回到主项目的 Jittor 环境，安装训练依赖并启动微调。训练冻结 SAR 专家骨干，按下游六类任务重新初始化分类层，微调分割头。[转换环境与 CPT 权重准备](../convert/README.md#sar-训练初始权重)

```bash
conda activate crossearth-jittor
python -m pip install -r requirements-train.txt
python -m crossearth-sar.train --config crossearth-sar/configs/DG/vv2f_train.json \
  --data-root data/AIR-PolarSAR-Seg-2.0 --work-dir work_dirs/sar_vv2f
```

训练日志写入工作目录的 `metrics.jsonl`。续训时使用相同配置、CPT 权重和工作目录，在训练命令末尾加 `--resume`，从 `latest.pkl` 恢复。

### 测试训练权重

使用同一 CPT 骨干加载 `final.pkl`，在全部 309 张全极化图块上计算各类 IoU 和 mIoU。评测最佳检查点时，将 `final.pkl` 换为 `best.pkl`。

```bash
python -m crossearth-sar.train --config crossearth-sar/configs/DG/vv2f_train.json \
  --data-root data/AIR-PolarSAR-Seg-2.0 --work-dir work_dirs/sar_vv2f \
  --test work_dirs/sar_vv2f/final.pkl --output work_dirs/sar_vv2f/test.json
```
