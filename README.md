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

### V100 推理结果

我们在 NVIDIA Tesla V100（32 GB）上完成了 20 项整集推理评测。[下载结果总表（CSV）](docs/results.csv)

#### CrossEarth

| 数据集 | 源域 → 目标域 | 验证影像数 | PyTorch mIoU（%） | Jittor mIoU（%） |
| --- | --- | ---: | ---: | ---: |
| ISPRS | Potsdam IRRG → Vaihingen IRRG | 398 | 67.50 | 67.50 |
| ISPRS | Potsdam RGB → Vaihingen IRRG | 398 | 61.89 | 61.89 |
| LoveDA | Rural → Urban | 677 | 57.94 | 57.94 |
| LoveDA | Urban → Rural | 992 | 46.62 | 46.62 |

#### CrossEarth-SAR-L

| 源极化 → 目标极化 | 验证图块数 | PyTorch mIoU（%） | Jittor mIoU（%） |
| --- | ---: | ---: | ---: |
| VV → Full | 309 | 75.38 | 75.38 |
| Full → VV | 309 | 72.68 | 72.68 |
| HH → Full | 309 | 69.78 | 69.78 |
| Full → HH | 309 | 68.95 | 68.95 |

#### CrossEarth-Gate

| 数据集 | 源域 → 目标域 | 验证图块数 | PyTorch mIoU（%） | Jittor mIoU（%） |
| --- | --- | ---: | ---: | ---: |
| ISPRS | Potsdam RGB → Vaihingen IRRG | 398 | 68.24 | 68.24 |
| ISPRS | Vaihingen IRRG → Potsdam RGB | 2016 | 62.40 | 62.40 |
| LoveDA | Rural → Urban | 2708 | 56.50 | 56.50 |
| LoveDA | Urban → Rural | 3968 | 49.12 | 49.12 |

#### Earth-Adapter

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

### 分割效果

#### CrossEarth 在 LoveDA 上的预测

![LoveDA 的城区街道和乡村河道，依次展示输入影像、人工标注与 CrossEarth 预测](docs/figures/loveda-crossearth.png)

#### CrossEarth-SAR-L 在不同极化输入上的预测

![两个 SAR 图块的全极化和单极化输入、人工标注与 CrossEarth-SAR-L 预测](docs/figures/sar-polarization.png)

#### Gate 与 Earth-Adapter 在相同 LoveDA 图块上的预测

![LoveDA 两个 512×512 图块的输入、人工标注、CrossEarth-Gate 和 Earth-Adapter 预测](docs/figures/loveda-adapters.png)

#### Vaihingen 与 Potsdam 的跨城市预测

![Vaihingen 街区和 Potsdam 道路车辆的三列 Jittor 预测对照](docs/figures/isprs-adapters.png)

## Notice

使用 `convert` 将 PyTorch 权重转换为 Jittor 权重，具体用法见[权重转换说明](convert/README.md)。

## ToDo List

| 功能 | 完成状态 |
| --- | :---: |
| CrossEarth 系列的 Jittor 模型实现 | ✅ |
| 基于 Jittor 的推理与评测 | ✅ |
| 基于 Jittor 的训练 | |
