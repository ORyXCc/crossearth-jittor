# CrossEarth-Jittor

## Introduction

CrossEarth-Jittor 是基于 Jittor 的 CrossEarth 系列库，用于跨域遥感影像语义分割。[Jittor](https://github.com/Jittor/jittor) · [CrossEarth 系列](https://crossearth.cn/)

[CrossEarth](crossearth/) · [CrossEarth-SAR-L](crossearth-sar/) · [CrossEarth-Gate](crossearth-gate/) · [Earth-Adapter](earth-adapter/)

## Install

以下示例使用 Linux、NVIDIA GPU、C++ 编译器和 CUDA 工具链（含 `nvcc`）。

```bash
git clone https://github.com/ORyXCc/crossearth-jittor.git
cd crossearth-jittor
conda create -n crossearth-jittor python=3.10 -y
conda activate crossearth-jittor
export NVCC_PREPEND_FLAGS="--pre-include=array ${NVCC_PREPEND_FLAGS:-}"
python -m pip install -r requirements.txt 'huggingface_hub>=0.34'
```

## Getting Started

### 下载数据

| 项目 | 数据下载与准备 |
| --- | --- |
| CrossEarth | [LoveDA 验证集（Val.zip）](https://zenodo.org/records/5706578/files/Val.zip) · [ISPRS Potsdam 和 Vaihingen](https://www.isprs.org/resources/datasets/benchmarks/UrbanSemLab/Default.aspx) · [CrossEarth 数据准备说明](https://github.com/VisionXLab/CrossEarth/tree/main/benchmarks) |
| CrossEarth-SAR-L | [AIR-PolSAR-Seg-2.0（ZIP）](https://huggingface.co/datasets/conquer997/CrossEarth-SAR-Benchmarks/resolve/04ff4de9d206cc0e361b8d82f375645e5e950a7f/AIR-PolarSAR-Seg-2.0.zip) · [CrossEarth-SAR 基准合集](https://huggingface.co/datasets/conquer997/CrossEarth-SAR-Benchmarks) |
| CrossEarth-Gate | [域适应（DA）图块](https://huggingface.co/datasets/wsdwJohn1231/Geo_dataset) · [域泛化（DG）用的 Potsdam 和 CASID 数据](https://huggingface.co/datasets/Cusyoung/CrossEarth-Benchmark/tree/main) · [RescueNet](https://doi.org/10.6084/m9.figshare.c.6647354.v1) · [Gate 数据准备说明](https://github.com/ShileiCao/CrossEarth-Gate#-dataset-preparation) |
| Earth-Adapter | [LoveDA、Potsdam 和 Vaihingen 的 512×512 图块](https://huggingface.co/datasets/wsdwJohn1231/Geo_dataset) · [Earth-Adapter 数据准备说明](https://github.com/VisionXLab/Earth-Adapter#-dataset-preparation) |

下面以 CrossEarth 在 LoveDA 上的 Rural → Urban 任务为例。将 `Val.zip` 解压到 `data/LoveDA/`，即可在 `Val/Urban/` 下找到影像目录 `images_png/` 和标注目录 `masks_png/`。[数据来源与目录结构](docs/data.md)

### 下载权重

从 Hugging Face 下载 Rural → Urban 的 Jittor 权重。

```bash
hf download OryXcc/CrossEarth-Jittor loveda_r2u.pth --local-dir checkpoints
```

Gate 和 Earth-Adapter 还需下载共享骨干 `dinov2_earth_patch16.pth`。[CrossEarth、SAR-L 和 Gate 的任务权重](https://huggingface.co/OryXcc/CrossEarth-Jittor) · [Earth-Adapter 的任务权重与共享骨干](https://huggingface.co/OryXcc/Earth-Adapter-Jittor) · [各任务的文件名和保存位置](docs/weights.md)

### 推理与测试

对验证集中的一张影像运行推理，将逐像素的类别 ID 保存为 PNG。

```bash
python -m crossearth.predict --checkpoint checkpoints/loveda_r2u.pth \
  --image data/LoveDA/Val/Urban/images_png/3514.png --output work_dirs/3514_mask.png
```

在整个 Urban 验证集上测试同一权重，将 mIoU 和各类别 IoU 保存为 JSON。

```bash
python -m crossearth.evaluate --checkpoint checkpoints/loveda_r2u.pth \
  --config crossearth/configs/loveda_r2u.json --data-root data/LoveDA/Val/Urban \
  --output work_dirs/loveda_r2u.json
```

#### V100 推理结果

我们在 NVIDIA Tesla V100（32 GB）上完成了 20 项整集推理评测。[下载结果总表（CSV）](docs/results.csv)

##### CrossEarth

| 数据集 | 源域 → 目标域 | 验证影像数 | PyTorch mIoU（%） | Jittor mIoU（%） |
| --- | --- | ---: | ---: | ---: |
| ISPRS | Potsdam IRRG → Vaihingen IRRG | 398 | 67.50 | 67.50 |
| ISPRS | Potsdam RGB → Vaihingen IRRG | 398 | 61.89 | 61.89 |
| LoveDA | Rural → Urban | 677 | 57.94 | 57.94 |
| LoveDA | Urban → Rural | 992 | 46.62 | 46.62 |

##### CrossEarth-SAR-L

| 源极化 → 目标极化 | 验证图块数 | PyTorch mIoU（%） | Jittor mIoU（%） |
| --- | ---: | ---: | ---: |
| VV → Full | 309 | 75.38 | 75.38 |
| Full → VV | 309 | 72.68 | 72.68 |
| HH → Full | 309 | 69.78 | 69.78 |
| Full → HH | 309 | 68.95 | 68.95 |

##### CrossEarth-Gate

| 数据集 | 源域 → 目标域 | 验证图块数 | PyTorch mIoU（%） | Jittor mIoU（%） |
| --- | --- | ---: | ---: | ---: |
| ISPRS | Potsdam RGB → Vaihingen IRRG | 398 | 68.24 | 68.24 |
| ISPRS | Vaihingen IRRG → Potsdam RGB | 2016 | 62.40 | 62.40 |
| LoveDA | Rural → Urban | 2708 | 56.50 | 56.50 |
| LoveDA | Urban → Rural | 3968 | 49.12 | 49.12 |

##### Earth-Adapter

| 设置 | 数据集 | 源域 → 目标域 | 验证图块数 | PyTorch mIoU（%） | Jittor mIoU（%） |
| --- | --- | --- | ---: | ---: | ---: |
| DA | ISPRS | Potsdam RGB → Vaihingen IRRG | 398 | 66.84 | 66.84 |
| DA | ISPRS | Vaihingen IRRG → Potsdam RGB | 2016 | 61.99 | 61.99 |
| DA | LoveDA | Rural → Urban | 2708 | 55.51 | 55.51 |
| DA | LoveDA | Urban → Rural | 3968 | 49.08 | 49.08 |
| DG | ISPRS | Potsdam RGB → Vaihingen IRRG | 398 | 64.93 | 64.93 |
| DG | ISPRS | Vaihingen IRRG → Potsdam RGB | 2016 | 55.06 | 55.06 |
| DG | LoveDA | Rural → Urban | 2708 | 59.02 | 59.02 |
| DG | LoveDA | Urban → Rural | 3968 | 45.66 | 45.66 |

#### 分割效果

##### CrossEarth 在 LoveDA 上的预测

![LoveDA 的城区街道和乡村河道，依次展示输入影像、人工标注与 CrossEarth 预测](docs/figures/loveda-crossearth.png)

##### CrossEarth-SAR-L 在不同极化输入上的预测

![两个 SAR 图块的全极化和单极化输入、人工标注与 CrossEarth-SAR-L 预测](docs/figures/sar-polarization.png)

##### Gate 与 Earth-Adapter 在相同 LoveDA 图块上的预测

![LoveDA 两个 512×512 图块的输入、人工标注、CrossEarth-Gate 和 Earth-Adapter 预测](docs/figures/loveda-adapters.png)

##### Vaihingen 与 Potsdam 的跨城市预测

![Vaihingen 街区和 Potsdam 道路车辆的三列 Jittor 预测对照](docs/figures/isprs-adapters.png)

### 训练

各子项目的训练说明包含数据准备、配置文件、断点续训和验证方法。

| 项目 | 训练任务 | 源域 → 目标域 |
| --- | --- | --- |
| [CrossEarth](crossearth/README.md#训练) | 监督域泛化 | Potsdam RGB → Vaihingen IRRG |
| [CrossEarth-SAR-L](crossearth-sar/README.md#训练) | 跨极化微调 | AIR-PolSAR-Seg-2.0 的 VV → Full |
| [CrossEarth-Gate](crossearth-gate/README.md#训练) | 域适应 | Potsdam RGB → Vaihingen IRRG |
| [Earth-Adapter](earth-adapter/README.md#训练) | 域泛化 | Potsdam RGB → Vaihingen IRRG |

#### CrossEarth-Gate 训练示例

以 Potsdam RGB → Vaihingen IRRG 域适应为例，模型使用 Potsdam 标签学习源域分割，并用 EMA 教师为 Vaihingen 训练图块生成伪标签。将 `potsdamRGB/` 和 `vaihingen/` 放在 `data/Geo_dataset/` 下，然后从仓库根目录运行以下命令。[训练数据目录](docs/data.md#训练数据) · [初始权重](docs/weights.md#光学模型训练)

```bash
python -m pip install -r requirements-train.txt
hf download OryXcc/Earth-Adapter-Jittor dinov2_earth_patch16.pth --local-dir earth-adapter/checkpoints
python -m crossearth-gate.train --config crossearth-gate/configs/DA/pr2vi_train.json \
  --data-root data/Geo_dataset \
  --backbone earth-adapter/checkpoints/dinov2_earth_patch16.pth \
  --work-dir work_dirs/gate_pr2vi
```

默认更新参数 20,000 次，每 2,000 次更新验证一次。另有 500 个批次用于 Fisher 梯度统计，训练日志因此共计 20,500 次迭代。损失和验证指标保存在 `work_dirs/gate_pr2vi/metrics.jsonl`。[断点续训与测试](crossearth-gate/README.md#训练)

#### 训练复现结果

三组实验均从 Potsdam RGB 迁移到 Vaihingen IRRG。每个模型分别用 PyTorch 和 Jittor 在单张 V100 上训练一次。表中六类 mIoU 由各自的最终检查点在全部 398 张 Vaihingen 验证图块上独立测得。Gate 和 Earth-Adapter 使用保留边界的标注，CrossEarth 使用去边界标注。

| 模型与训练任务 | PyTorch mIoU（%） | Jittor mIoU（%） |
| --- | ---: | ---: |
| CrossEarth-Gate（域适应） | 66.85 | 67.18 |
| Earth-Adapter（域泛化） | 60.91 | 60.05 |
| CrossEarth（监督域泛化基线） | 46.32 | 40.86 |

**与论文训练设置的差异**

- **CrossEarth-Gate** 沿用论文的 512×512 图块、有效批量 2 和 20,000 步训练。PyTorch 每步处理 2 对源域与目标域图块，Jittor 每次处理 1 对，累积 2 次再更新。论文正文给出的解码器和适配模块学习率为 `1e-5`，两端复现均采用作者 P2V 公开配置的 `1e-4`。[论文实验设置](https://arxiv.org/html/2511.20302v3) · [作者 P2V 配置](https://github.com/ShileiCao/CrossEarth-Gate/blob/main/configs/DA/dinov2/crossearth_gate/pr2vi.py#L27)
- **Earth-Adapter** 沿用作者的 P2V 域泛化配置，训练 20,000 步。PyTorch 每步处理 4 张源域图块，Jittor 逐张累积 4 次再更新。论文表 1 的 P2V 结果对应作者第 6,000 步的最佳检查点，本表取第 20,000 步。[论文表 1](https://arxiv.org/html/2504.06220v3) · [作者训练日志](https://github.com/VisionXLab/Earth-Adapter/blob/main/training_log/dg_p2v.log#L5233)
- **CrossEarth** 沿用论文的 batch size 1 和 30,000 步设置。两端均只用源域分割监督训练 LoRAReins 和 Mask2Former。论文完整方法还包含 Earth-Style Injection、掩码图像建模和一致性损失。[CrossEarth 论文](https://arxiv.org/html/2410.22629v3#S5.SS1)

## Notice

原项目发布的 PyTorch 权重可在独立的 Conda 环境中转换，步骤见[权重转换说明](convert/README.md)。

## ToDo List

| 功能 | 完成状态 |
| --- | :---: |
| CrossEarth 系列的 Jittor 模型实现 | ✅ |
| 基于 Jittor 的推理与评测 | ✅ |
| 基于 Jittor 的训练 | [训练指南](#训练) |
