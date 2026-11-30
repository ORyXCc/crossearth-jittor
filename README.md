# CrossEarth-Jittor

## Introduction

本仓库提供 CrossEarth 系列四个项目的 [Jittor](https://github.com/Jittor/jittor) 实现，支持单图推理、整集测试和训练。

[CrossEarth 系列](https://crossearth.cn/) 用于跨域遥感影像语义分割，涵盖基准模型和参数高效微调策略。

| 项目与官方代码 | 论文与发表信息 | 本仓库 Jittor 入口 |
| --- | --- | --- |
| [CrossEarth](https://github.com/VisionXLab/CrossEarth) | [IEEE TPAMI](https://doi.org/10.1109/TPAMI.2025.3649001)，2025 年录用，2026 年 5 月刊发 | [指南](crossearth/README.md) · [推理](crossearth/predict.py) · [测试](crossearth/evaluate.py) · [训练](crossearth/train.py) |
| [CrossEarth-SAR](https://github.com/VisionXLab/CrossEarth-SAR) | [AAAI 2027 under review](https://arxiv.org/abs/2603.12008) | [SAR-L 指南](crossearth-sar/README.md) · [推理](crossearth-sar/predict.py) · [测试](crossearth-sar/evaluate.py) · [训练](crossearth-sar/train.py) |
| [CrossEarth-Gate](https://github.com/ShileiCao/CrossEarth-Gate) | [CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/html/Cao_CrossEarth-Gate_Fisher-Guided_Adaptive_Tuning_Engine_for_Efficient_Adaptation_of_Cross-Domain_CVPR_2026_paper.html) | [指南](crossearth-gate/README.md) · [推理](crossearth-gate/predict.py) · [测试](crossearth-gate/evaluate.py) · [训练](crossearth-gate/train.py) |
| [Earth-Adapter](https://github.com/VisionXLab/Earth-Adapter) | [AAAI 2026](https://doi.org/10.1609/aaai.v40i6.42498) | [指南](earth-adapter/README.md) · [推理](earth-adapter/predict.py) · [测试](earth-adapter/evaluate.py) · [训练](earth-adapter/train.py) |

[数据集准备](#dataset-zoo) · [模型权重](#model-zoo) · [单图推理](#单图推理) · [整集测试](#整集测试) · [分割效果](#qualitative-results) · [训练](#训练) · [引用](#citation)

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

### Dataset Zoo

本仓库提供 ISPRS Potsdam / Vaihingen、LoveDA 和 AIR-PolSAR-Seg-2.0 的训练或测试配置。表中也列出四个原项目使用的其他下游基准。各配置的影像路径、标签目录与划分见[数据准备说明](docs/data.md)。

| 数据集 | 适用项目 | 任务与数据版本 | 下载 |
| --- | --- | --- | --- |
| ISPRS Potsdam / Vaihingen | CrossEarth、CrossEarth-Gate、Earth-Adapter | 跨城市与波段分割。CrossEarth 在 Vaihingen 上使用去边界标注，Gate 和 Earth-Adapter 使用保留边界的 512×512 图块。 | [ISPRS 原始影像与标注](https://www.isprs.org/resources/datasets/benchmarks/UrbanSemLab/Default.aspx) · [Potsdam RGB 图块](https://huggingface.co/datasets/wsdwJohn1231/Geo_dataset/tree/main/potsdamRGB) · [Vaihingen 图块](https://huggingface.co/datasets/wsdwJohn1231/Geo_dataset/tree/main/vaihingen) |
| LoveDA | CrossEarth、CrossEarth-Gate、Earth-Adapter | Rural ↔ Urban。CrossEarth 使用 1024×1024 原图，Gate 和 Earth-Adapter 使用 512×512 图块。 | [Train.zip](https://zenodo.org/records/5706578/files/Train.zip) · [Val.zip](https://zenodo.org/records/5706578/files/Val.zip) · [Test.zip](https://zenodo.org/records/5706578/files/Test.zip) · [512×512 图块](https://huggingface.co/datasets/wsdwJohn1231/Geo_dataset/tree/main/loveda_uda) |
| AIR-PolSAR-Seg-2.0 | CrossEarth-SAR-L | VV、HH 与全极化之间的迁移。下游训练使用 `traindata/train/`，评测使用 `testdata/val/`。 | [AIR-PolarSAR-Seg-2.0.zip](https://huggingface.co/datasets/conquer997/CrossEarth-SAR-Benchmarks/resolve/main/AIR-PolarSAR-Seg-2.0.zip) |
| CASID | CrossEarth、CrossEarth-Gate | 上游跨气候带域泛化基准。 | [Sub](https://huggingface.co/datasets/Cusyoung/CrossEarth-Benchmark/resolve/main/Sub.zip) · [Tem](https://huggingface.co/datasets/Cusyoung/CrossEarth-Benchmark/resolve/main/Tem.zip) · [Tms](https://huggingface.co/datasets/Cusyoung/CrossEarth-Benchmark/resolve/main/Tms.zip) · [Trf](https://huggingface.co/datasets/Cusyoung/CrossEarth-Benchmark/resolve/main/Trf.zip) |
| Potsdam / RescueNet | CrossEarth、CrossEarth-Gate | 上游 Potsdam → RescueNet 灾后场景分割。 | [Potsdam_rescue.zip](https://huggingface.co/datasets/Cusyoung/CrossEarth-Benchmark/resolve/main/Potsdam_rescue.zip) · [RescueNet 官方数据](https://doi.org/10.6084/m9.figshare.c.6647354.v1) |
| WHU Building | CrossEarth | 上游航空与卫星建筑物提取。 | [whu building.zip](https://huggingface.co/datasets/Cusyoung/CrossEarth-Benchmark/resolve/main/whu%20building.zip) |
| DeepGlobe / Massachusetts Roads | CrossEarth | 上游 DeepGlobe → Massachusetts 道路提取。 | [DeepGlobe.zip](https://huggingface.co/datasets/Cusyoung/CrossEarth-Benchmark/resolve/main/DeepGlobe.zip) · [Massachusetts.zip](https://huggingface.co/datasets/Cusyoung/CrossEarth-Benchmark/resolve/main/Massachusetts.zip) |
| DDHR-SK | CrossEarth-SAR-L | 上游跨区域、跨平台 SAR 基准。 | [DDHRNet-DATA.zip](https://huggingface.co/datasets/conquer997/CrossEarth-SAR-Benchmarks/resolve/main/DDHRNet-DATA.zip) |
| OpenEarthMap-SAR | CrossEarth-SAR-L | 上游 OpenEarthMap-SAR ↔ DDHR-SK 跨平台基准。 | [DFC25.zip](https://huggingface.co/datasets/conquer997/CrossEarth-SAR-Benchmarks/resolve/main/DFC25.zip) |
| FUSAR-Map | CrossEarth-SAR-L | 上游跨区域、极化与波段 SAR 基准。 | [FUSAR-Map.zip](https://huggingface.co/datasets/conquer997/CrossEarth-SAR-Benchmarks/resolve/main/FUSAR-Map.zip) |
| SARBuD | CrossEarth-SAR-L | 上游 SARBuD ↔ AIR-PolSAR-Seg-2.0 跨波段基准。 | [SARBuD1.0.zip](https://huggingface.co/datasets/conquer997/CrossEarth-SAR-Benchmarks/resolve/main/SARBuD1.0.zip) |
| WHU-OPT-SAR | CrossEarth-SAR-L | 上游 WHU-OPT-SAR ↔ DDHR-SK 跨平台与波段基准。 | [whu-opt-sar.zip](https://huggingface.co/datasets/conquer997/CrossEarth-SAR-Benchmarks/resolve/main/whu-opt-sar.zip) |

#### LoveDA 验证集目录示例

在仓库根目录下，将 LoveDA 的 `Val.zip` 解压到 `data/LoveDA/`。每个区域的 `images_png/` 存放影像，`masks_png/` 存放同名的分割标注。

```text
data/LoveDA/
└── Val/
    ├── Urban/
    │   ├── images_png/      # 677 张城区影像
    │   │   ├── 3514.png
    │   │   ├── 3515.png
    │   │   └── …
    │   └── masks_png/       # 677 张对应标注
    │       ├── 3514.png
    │       ├── 3515.png
    │       └── …
    └── Rural/
        ├── images_png/      # 992 张乡村影像
        │   ├── 2522.png
        │   ├── 2523.png
        │   └── …
        └── masks_png/       # 992 张对应标注
            ├── 2522.png
            ├── 2523.png
            └── …
```

下文 CrossEarth 的 Rural → Urban 单图推理示例读取 `data/LoveDA/Val/Urban/images_png/3514.png`。整集测试时，`--data-root` 随目标域切换。Rural → Urban 使用 `data/LoveDA/Val/Urban`，Urban → Rural 使用 `data/LoveDA/Val/Rural`。

### Model Zoo

按任务方向下载相应权重。DA 表示域适应，DG 表示域泛化。CrossEarth-Gate 和 Earth-Adapter 推理时还需表中的共享骨干，三个光学项目训练时也使用该骨干。

| 模型 | 数据集与任务 | 权重下载 | 保存目录 |
| --- | --- | --- | --- |
| CrossEarth | ISPRS · DG | [Potsdam IRRG → Vaihingen](https://huggingface.co/OryXcc/CrossEarth-Jittor/resolve/ca2f509948eaaf51331fe1cbbb5427cec51172fa/potsdam_irrg.pth) · [Potsdam RGB → Vaihingen](https://huggingface.co/OryXcc/CrossEarth-Jittor/resolve/9e32c322846801224ed6e3d50615fa5e339ac4ed/potsdam_rgb.pth) | `checkpoints/` |
| CrossEarth | LoveDA · DG | [Rural → Urban](https://huggingface.co/OryXcc/CrossEarth-Jittor/resolve/ca2f509948eaaf51331fe1cbbb5427cec51172fa/loveda_r2u.pth) · [Urban → Rural](https://huggingface.co/OryXcc/CrossEarth-Jittor/resolve/9e32c322846801224ed6e3d50615fa5e339ac4ed/loveda_u2r.pth) | `checkpoints/` |
| CrossEarth-SAR-L | AIR-PolSAR-Seg-2.0 · 跨极化 | [VV → Full](https://huggingface.co/OryXcc/CrossEarth-Jittor/resolve/9e32c322846801224ed6e3d50615fa5e339ac4ed/sar/vv2f.pth) · [Full → VV](https://huggingface.co/OryXcc/CrossEarth-Jittor/resolve/9e32c322846801224ed6e3d50615fa5e339ac4ed/sar/f2vv.pth) · [HH → Full](https://huggingface.co/OryXcc/CrossEarth-Jittor/resolve/9e32c322846801224ed6e3d50615fa5e339ac4ed/sar/hh2f.pth) · [Full → HH](https://huggingface.co/OryXcc/CrossEarth-Jittor/resolve/9e32c322846801224ed6e3d50615fa5e339ac4ed/sar/f2hh.pth) | `checkpoints/sar/` |
| CrossEarth-Gate | ISPRS、LoveDA · DA | [Potsdam RGB → Vaihingen](https://huggingface.co/OryXcc/CrossEarth-Jittor/resolve/9e32c322846801224ed6e3d50615fa5e339ac4ed/gate/pr2vi.pth) · [Vaihingen → Potsdam RGB](https://huggingface.co/OryXcc/CrossEarth-Jittor/resolve/9e32c322846801224ed6e3d50615fa5e339ac4ed/gate/vi2pr.pth) · [Rural → Urban](https://huggingface.co/OryXcc/CrossEarth-Jittor/resolve/9e32c322846801224ed6e3d50615fa5e339ac4ed/gate/r2u.pth) · [Urban → Rural](https://huggingface.co/OryXcc/CrossEarth-Jittor/resolve/9e32c322846801224ed6e3d50615fa5e339ac4ed/gate/u2r.pth) | `checkpoints/gate/` |
| CrossEarth-Gate | ISPRS → RescueNet · DG | [Potsdam IRRG → RescueNet](https://huggingface.co/OryXcc/CrossEarth-Jittor/resolve/9e32c322846801224ed6e3d50615fa5e339ac4ed/gate/pi2r.pth) · [Potsdam RGB → RescueNet](https://huggingface.co/OryXcc/CrossEarth-Jittor/resolve/9e32c322846801224ed6e3d50615fa5e339ac4ed/gate/pr2r.pth) | `checkpoints/gate/` |
| CrossEarth-Gate | CASID · DG | [SubMs](https://huggingface.co/OryXcc/CrossEarth-Jittor/resolve/9e32c322846801224ed6e3d50615fa5e339ac4ed/gate/subms.pth) · [TemMs](https://huggingface.co/OryXcc/CrossEarth-Jittor/resolve/9e32c322846801224ed6e3d50615fa5e339ac4ed/gate/temms.pth) · [TroMs](https://huggingface.co/OryXcc/CrossEarth-Jittor/resolve/9e32c322846801224ed6e3d50615fa5e339ac4ed/gate/troms.pth) · [TroRf](https://huggingface.co/OryXcc/CrossEarth-Jittor/resolve/9e32c322846801224ed6e3d50615fa5e339ac4ed/gate/trorf.pth)（按训练源域） | `checkpoints/gate/` |
| Earth-Adapter | ISPRS、LoveDA · DA | [Potsdam RGB → Vaihingen](https://huggingface.co/OryXcc/Earth-Adapter-Jittor/resolve/24a6c60abed88e718a86cc70462664ef15b28208/da_p2v.pth) · [Vaihingen → Potsdam RGB](https://huggingface.co/OryXcc/Earth-Adapter-Jittor/resolve/24a6c60abed88e718a86cc70462664ef15b28208/da_v2p.pth) · [Rural → Urban](https://huggingface.co/OryXcc/Earth-Adapter-Jittor/resolve/24a6c60abed88e718a86cc70462664ef15b28208/da_r2u.pth) · [Urban → Rural](https://huggingface.co/OryXcc/Earth-Adapter-Jittor/resolve/24a6c60abed88e718a86cc70462664ef15b28208/da_u2r.pth) | `earth-adapter/checkpoints/` |
| Earth-Adapter | ISPRS、LoveDA · DG | [Potsdam RGB → Vaihingen](https://huggingface.co/OryXcc/Earth-Adapter-Jittor/resolve/24a6c60abed88e718a86cc70462664ef15b28208/dg_p2v.pth) · [Vaihingen → Potsdam RGB](https://huggingface.co/OryXcc/Earth-Adapter-Jittor/resolve/24a6c60abed88e718a86cc70462664ef15b28208/dg_v2p.pth) · [Rural → Urban](https://huggingface.co/OryXcc/Earth-Adapter-Jittor/resolve/24a6c60abed88e718a86cc70462664ef15b28208/dg_r2u.pth) · [Urban → Rural](https://huggingface.co/OryXcc/Earth-Adapter-Jittor/resolve/24a6c60abed88e718a86cc70462664ef15b28208/dg_u2r.pth) | `earth-adapter/checkpoints/` |
| 光学模型共享骨干 | DINOv2-L/16 | [dinov2_earth_patch16.pth](https://huggingface.co/OryXcc/Earth-Adapter-Jittor/resolve/24a6c60abed88e718a86cc70462664ef15b28208/dinov2_earth_patch16.pth) | `earth-adapter/checkpoints/` |
| CrossEarth-SAR-L 训练初始权重 | 持续预训练（CPT） | [crossearthsar_vitl.pth（原版 PyTorch）](https://huggingface.co/conquer997/CrossEarth-SAR/resolve/9968a5a13334ef092c5ae5509d9004e599e1a185/crossearthsar_vitl.pth) | `checkpoints/original/` |

SAR 微调前，将原版 CPT 权重转换为 `checkpoints/sar/cpt_model.pth`。[CPT 转换步骤](convert/README.md#sar-训练初始权重) · [文件名与权重目录](docs/weights.md)

例如，下载下文 LoveDA Rural → Urban 示例所用的 CrossEarth 权重。

```bash
hf download OryXcc/CrossEarth-Jittor loveda_r2u.pth --local-dir checkpoints
```

### 推理与测试

#### 单图推理

从仓库根目录运行与模型对应的一条命令。`--image` 指定输入影像，下例使用目标域验证图块，`--output` 保存从 0 开始的单通道类别 ID PNG。Gate 另传共享骨干，Earth-Adapter 通过配置从 `earth-adapter/checkpoints/` 加载任务权重与骨干。

```bash
# CrossEarth · LoveDA Rural → Urban
python -m crossearth.predict --checkpoint checkpoints/loveda_r2u.pth \
  --image data/LoveDA/Val/Urban/images_png/3514.png --output work_dirs/crossearth.png

# CrossEarth-SAR-L · AIR-PolSAR-Seg-2.0 VV → Full
python -m crossearth-sar.predict --checkpoint checkpoints/sar/vv2f.pth \
  --image data/AIR-PolarSAR-Seg-2.0/testdata/val/image_RGB/3_patch_512_3328_512.tiff \
  --output work_dirs/sar_vv2f.png

# CrossEarth-Gate · Potsdam RGB → Vaihingen IRRG（DA）
python -m crossearth-gate.predict --checkpoint checkpoints/gate/pr2vi.pth \
  --backbone earth-adapter/checkpoints/dinov2_earth_patch16.pth \
  --image data/Geo_dataset/vaihingen/img_dir/val/area10_0_2045_512_2557.png \
  --output work_dirs/gate_pr2vi.png

# Earth-Adapter · Potsdam RGB → Vaihingen IRRG（DG）
python -m earth-adapter.predict --config earth-adapter/configs/DG/dinov2/earth_adapter/pr2vi.json \
  --image data/Geo_dataset/vaihingen/img_dir/val/area10_0_2045_512_2557.png \
  --output work_dirs/earth_adapter_dg_pr2vi.png
```

#### 整集测试

以下命令评测 Model Zoo 中的任务权重。`--data-root` 指向配置所需的数据根目录，`--output` 将 mIoU、各类别 IoU 和混淆矩阵等结果保存为 JSON。如需同时导出预测掩码，可追加 `--pred-dir` 并指定输出目录。

```bash
# CrossEarth · LoveDA Urban 验证集
python -m crossearth.evaluate --checkpoint checkpoints/loveda_r2u.pth \
  --config crossearth/configs/loveda_r2u.json --data-root data/LoveDA/Val/Urban \
  --output work_dirs/loveda_r2u.json

# CrossEarth-SAR-L · AIR-PolSAR-Seg-2.0 全极化验证集
python -m crossearth-sar.evaluate --checkpoint checkpoints/sar/vv2f.pth \
  --config crossearth-sar/configs/sar_airpolsar_rgb.json \
  --data-root data/AIR-PolarSAR-Seg-2.0/testdata/val --output work_dirs/sar_vv2f.json

# CrossEarth-Gate · Vaihingen 验证集（DA）
python -m crossearth-gate.evaluate --checkpoint checkpoints/gate/pr2vi.pth \
  --backbone earth-adapter/checkpoints/dinov2_earth_patch16.pth \
  --config crossearth-gate/configs/DA/pr2vi.json --data-root data/Geo_dataset \
  --output work_dirs/gate_pr2vi.json

# Earth-Adapter · Vaihingen 验证集（DG）
python -m earth-adapter.evaluate --config earth-adapter/configs/DG/dinov2/earth_adapter/pr2vi.json \
  --data-root data/Geo_dataset --output work_dirs/earth_adapter_dg_pr2vi.json
```

#### V100 推理结果

在 NVIDIA Tesla V100（32 GB）上分别用原版 PyTorch 和 Jittor 加载发布权重，评测全部目标域验证图块。[下载结果总表（CSV）](docs/results.csv)

| 模型 | 设置 | 数据集 | 源域 → 目标域 | 验证图块数 | PyTorch mIoU（%） | Jittor mIoU（%） |
| --- | --- | --- | --- | ---: | ---: | ---: |
| CrossEarth | DG | ISPRS | Potsdam IRRG → Vaihingen IRRG | 398 | 67.50 | 67.50 |
| CrossEarth | DG | ISPRS | Potsdam RGB → Vaihingen IRRG | 398 | 61.89 | 61.89 |
| CrossEarth | DG | LoveDA | Rural → Urban | 677 | 57.94 | 57.94 |
| CrossEarth | DG | LoveDA | Urban → Rural | 992 | 46.62 | 46.62 |
| CrossEarth-SAR-L | 跨极化 | AIR-PolSAR-Seg-2.0 | VV → Full | 309 | 75.38 | 75.38 |
| CrossEarth-SAR-L | 跨极化 | AIR-PolSAR-Seg-2.0 | Full → VV | 309 | 72.68 | 72.68 |
| CrossEarth-SAR-L | 跨极化 | AIR-PolSAR-Seg-2.0 | HH → Full | 309 | 69.78 | 69.78 |
| CrossEarth-SAR-L | 跨极化 | AIR-PolSAR-Seg-2.0 | Full → HH | 309 | 68.95 | 68.95 |
| CrossEarth-Gate | DA | ISPRS | Potsdam RGB → Vaihingen IRRG | 398 | 68.24 | 68.24 |
| CrossEarth-Gate | DA | ISPRS | Vaihingen IRRG → Potsdam RGB | 2,016 | 62.40 | 62.40 |
| CrossEarth-Gate | DA | LoveDA | Rural → Urban | 2,708 | 56.50 | 56.50 |
| CrossEarth-Gate | DA | LoveDA | Urban → Rural | 3,968 | 49.12 | 49.12 |
| Earth-Adapter | DA | ISPRS | Potsdam RGB → Vaihingen IRRG | 398 | 66.84 | 66.84 |
| Earth-Adapter | DA | ISPRS | Vaihingen IRRG → Potsdam RGB | 2,016 | 61.99 | 61.99 |
| Earth-Adapter | DA | LoveDA | Rural → Urban | 2,708 | 55.51 | 55.51 |
| Earth-Adapter | DA | LoveDA | Urban → Rural | 3,968 | 49.08 | 49.08 |
| Earth-Adapter | DG | ISPRS | Potsdam RGB → Vaihingen IRRG | 398 | 64.93 | 64.93 |
| Earth-Adapter | DG | ISPRS | Vaihingen IRRG → Potsdam RGB | 2,016 | 55.06 | 55.06 |
| Earth-Adapter | DG | LoveDA | Rural → Urban | 2,708 | 59.02 | 59.02 |
| Earth-Adapter | DG | LoveDA | Urban → Rural | 3,968 | 45.66 | 45.66 |

#### Qualitative Results

##### CrossEarth on LoveDA

![Input image, ground truth and CrossEarth prediction for urban and rural LoveDA tiles.](docs/figures/loveda-crossearth.png)

##### CrossEarth-SAR-L across polarizations

![Full-polarization and VV inputs with ground truth and CrossEarth-SAR-L predictions on AIR-PolSAR-Seg-2.0.](docs/figures/sar-polarization.png)

##### CrossEarth-Gate and Earth-Adapter on LoveDA

![Input image, ground truth and domain adaptation predictions from CrossEarth-Gate and Earth-Adapter on the same LoveDA tiles.](docs/figures/loveda-adapters.png)

##### Cross-city predictions on Vaihingen and Potsdam

![CrossEarth-Gate (DA), Earth-Adapter (DA) and Earth-Adapter (DG) predictions on the same Vaihingen and Potsdam tiles.](docs/figures/isprs-adapters.png)

### 训练

四个子项目分别维护训练入口。以下为默认单卡配置，点击项目名称可查看数据目录、配置字段、断点续训和训练权重测试方法。

| 项目 | 配置 | 任务 | 每次更新的有效批量 | 参数更新次数 |
| --- | --- | --- | --- | ---: |
| [CrossEarth](crossearth/README.md#训练) | [pr2vi_train.json](crossearth/configs/DG/pr2vi_train.json) | Potsdam RGB → Vaihingen IRRG，监督域泛化 | 1 张源域图块 | 30,000 |
| [CrossEarth-SAR-L](crossearth-sar/README.md#训练) | [vv2f_train.json](crossearth-sar/configs/DG/vv2f_train.json) | AIR-PolSAR-Seg-2.0，VV → Full 微调 | 2 张 VV 图块 | 40,000 |
| [CrossEarth-Gate](crossearth-gate/README.md#训练) | [pr2vi_train.json](crossearth-gate/configs/DA/pr2vi_train.json) | Potsdam RGB → Vaihingen IRRG，域适应 | 2 对源域与目标域图块 | 20,000 |
| [Earth-Adapter](earth-adapter/README.md#训练) | [pr2vi.json](earth-adapter/configs/DG/dinov2/earth_adapter/pr2vi.json) | Potsdam RGB → Vaihingen IRRG，域泛化 | 4 张源域图块 | 20,000 |

先在 Jittor 环境中安装训练依赖。三个光学模型共用 DINOv2-L/16 初始权重，SAR 微调则需将持续预训练权重转换到 `checkpoints/sar/cpt_model.pth`。[训练数据目录](docs/data.md#训练数据) · [SAR 初始权重准备](convert/README.md#sar-训练初始权重)

```bash
python -m pip install -r requirements-train.txt
# CrossEarth、CrossEarth-Gate 和 Earth-Adapter 的初始骨干
hf download OryXcc/Earth-Adapter-Jittor dinov2_earth_patch16.pth --local-dir earth-adapter/checkpoints
```

#### CrossEarth-Gate 训练示例

将源域 `potsdamRGB/` 和目标域 `vaihingen/` 放在 `data/Geo_dataset/` 下。训练使用 Potsdam 的分割标注。Vaihingen 训练标注用于选择裁剪区域，目标域的分割监督来自 EMA 教师生成的伪标签。

```bash
python -m crossearth-gate.train --config crossearth-gate/configs/DA/pr2vi_train.json \
  --data-root data/Geo_dataset --backbone earth-adapter/checkpoints/dinov2_earth_patch16.pth \
  --work-dir work_dirs/gate_pr2vi
```

默认更新参数 20,000 次，每 2,000 次更新验证一次。另有 500 个批次用于 Fisher 梯度统计，训练日志因此共计 20,500 次迭代。损失和验证指标保存在 `work_dirs/gate_pr2vi/metrics.jsonl`。[断点续训与测试](crossearth-gate/README.md#训练)

#### 其他模型的训练命令

```bash
# CrossEarth · Potsdam RGB → Vaihingen IRRG，监督基线
python -m crossearth.train --config crossearth/configs/DG/pr2vi_train.json \
  --data-root data --work-dir work_dirs/crossearth_pr2vi

# CrossEarth-SAR-L · VV → Full，下游微调
python -m crossearth-sar.train --config crossearth-sar/configs/DG/vv2f_train.json \
  --data-root data/AIR-PolarSAR-Seg-2.0 --work-dir work_dirs/sar_vv2f

# Earth-Adapter · Potsdam RGB → Vaihingen IRRG，域泛化
python -m earth-adapter.train --config earth-adapter/configs/DG/dinov2/earth_adapter/pr2vi.json \
  --data-root data/Geo_dataset --checkpoint-dir earth-adapter/checkpoints \
  --work-dir work_dirs/earth_adapter_dg_pr2vi
```

使用相同的配置、初始权重和工作目录，在训练命令末尾追加 `--resume` 可从最近的检查点续训。

#### 训练复现结果

在 Potsdam RGB → Vaihingen IRRG 任务上，每个模型分别用 PyTorch 和 Jittor 在单张 V100 上训练一次。复现结果均在全部 398 张 Vaihingen 验证图块上计算六类 mIoU，使用保留边界的标注。CrossEarth-Gate 报告第 20,000 步的最终结果。Earth-Adapter 每 2,000 步评测一次，分别报告两个框架在训练期间取得的最高验证 mIoU。

| 模型与训练任务 | 论文 mIoU（%） | PyTorch mIoU（%） | Jittor mIoU（%） |
| --- | ---: | ---: | ---: |
| CrossEarth-Gate（域适应） | [68.2（表 3）](https://arxiv.org/html/2511.20302v3#S5.T3) | 66.85 | 67.18 |
| Earth-Adapter（域泛化） | [64.9（表 1）](https://arxiv.org/html/2504.06220v3#S4.T1) | 62.58（第 4,000 步） | 60.43（第 14,000 步） |

**与论文训练设置的差异**

- **CrossEarth-Gate** 使用 512×512 图块，有效批量为 2，共训练 20,000 步。PyTorch 每步处理 2 对源域与目标域图块，Jittor 每次处理 1 对，累积 2 次再更新。两种框架的解码器和适配模块均使用 `1e-4` 学习率。[作者 P2V 配置](https://github.com/ShileiCao/CrossEarth-Gate/blob/main/configs/DA/dinov2/crossearth_gate/pr2vi.py#L27)
- **Earth-Adapter** 沿用作者的 P2V 域泛化配置，训练 20,000 步。PyTorch 每步处理 4 张源域图块，Jittor 逐张累积 4 次再更新。作者在第 6,000 步取得最佳验证结果。[作者训练日志](https://github.com/VisionXLab/Earth-Adapter/blob/main/training_log/dg_p2v.log#L5233)

## Notice

原版 PyTorch 权重由各项目作者发布，可在独立的 Conda 环境中转换。[CrossEarth 原始权重](https://huggingface.co/Cusyoung/CrossEarth) · [CrossEarth-SAR 原始权重](https://huggingface.co/conquer997/CrossEarth-SAR) · [CrossEarth-Gate 作者权重包](https://drive.google.com/file/d/1kttgCkPi5yy383upm6Hte9FnUqVcxNgD/view) · [Earth-Adapter 原始权重](https://huggingface.co/wsdwJohn1231/Earth-Adapter) · [权重转换说明](convert/README.md)

## Citation

使用本仓库开展研究时，请引用 Jittor 及所使用模型的原始论文。

<details>
<summary>Jittor 与四个模型的 BibTeX</summary>

```bibtex
@article{hu2020jittor,
  title   = {{Jittor}: a novel deep learning framework with meta-operators and unified graph execution},
  author  = {Hu, Shi-Min and Liang, Dun and Yang, Guo-Ye and Yang, Guo-Wei and Zhou, Wen-Yang},
  journal = {Science China Information Sciences},
  year    = {2020},
  volume  = {63},
  number  = {12},
  pages   = {222103},
  doi     = {10.1007/s11432-020-3097-4}
}

@article{gong2026crossearth,
  title   = {{CrossEarth}: Geospatial Vision Foundation Model for Domain Generalizable Remote Sensing Semantic Segmentation},
  author  = {Gong, Ziyang and Wei, Zhixiang and Wang, Di and Hu, Xiaoxing and Ma, Xianzheng and Chen, Hongruixuan and Jia, Yuru and Deng, Yupeng and Ji, Zhenming and Zhu, Xiangwei and Yang, Xue and Yokoya, Naoto and Zhang, Jing and Du, Bo and Yan, Junchi and Zhang, Liangpei},
  journal = {IEEE Transactions on Pattern Analysis and Machine Intelligence},
  year    = {2026},
  volume  = {48},
  number  = {5},
  pages   = {5147--5164},
  doi     = {10.1109/TPAMI.2025.3649001}
}

@article{ye2026crossearthsar,
  title   = {{CrossEarth-SAR}: A {SAR}-Centric and Billion-Scale Geospatial Foundation Model for Domain Generalizable Semantic Segmentation},
  author  = {Ye, Ziqi and Gong, Ziyang and Liao, Ning and Hu, Xiaoxing and Wang, Di and Chen, Hongruixuan and Huang, Chen and He, Yiguo and Jia, Yuru and Wang, Xiaoxing and Wang, Haipeng and Yang, Xue and Yan, Junchi},
  journal = {arXiv preprint arXiv:2603.12008},
  year    = {2026},
  doi     = {10.48550/arXiv.2603.12008}
}

@inproceedings{cao2026crossearthgate,
  title     = {{CrossEarth-Gate}: Fisher-Guided Adaptive Tuning Engine for Efficient Adaptation of Cross-Domain Remote Sensing Semantic Segmentation},
  author    = {Cao, Shilei and Gong, Ziyang and Lin, Hehai and Liu, Yang and Cheng, Jiashun and Hu, Xiaoxing and Liang, Haoyuan and Li, Guowen and Qin, Chengwei and Cheng, Hong and Yang, Xue and Zheng, Juepeng and Fu, Haohuan},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year      = {2026},
  pages     = {13222--13233}
}

@inproceedings{hu2026earthadapter,
  title     = {{Earth-Adapter}: Bridge the Geospatial Domain Gaps with a Frequency-Guided Mixture of Adapters},
  author    = {Hu, Xiaoxing and Gong, Ziyang and Wang, Yupei and Jia, Yuru and Lin, Fei and Gao, Dexiang and An, Ke and Han, Jianhong and Sun, Zhuoran and Luo, Gen and Yang, Xue},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2026},
  volume    = {40},
  number    = {6},
  pages     = {4941--4949},
  doi       = {10.1609/aaai.v40i6.42498}
}
```

</details>

## References

| 项目 | 与本仓库的关系 |
| --- | --- |
| [Jittor](https://github.com/Jittor/jittor) | 四个模型的训练、推理和评测框架。 |
| [CrossEarth](https://github.com/VisionXLab/CrossEarth) · [CrossEarth-SAR](https://github.com/VisionXLab/CrossEarth-SAR) · [CrossEarth-Gate](https://github.com/ShileiCao/CrossEarth-Gate) · [Earth-Adapter](https://github.com/VisionXLab/Earth-Adapter) | 原始模型实现、实验配置和作者发布的权重。 |
| [JSeg](https://github.com/Jittor/JSeg) · [JDet](https://github.com/Jittor/JDet) | Jittor 生态中的语义分割与遥感目标检测工具箱，可参考其配置和命令行用法。 |
| [MMSegmentation](https://github.com/open-mmlab/mmsegmentation) · [MMDetection](https://github.com/open-mmlab/mmdetection) | 原版 PyTorch 分割流程及 Mask2Former 分割头的参考实现。 |
| [MMEngine](https://github.com/open-mmlab/mmengine) · [MMCV](https://github.com/open-mmlab/mmcv) | 原项目使用的训练引擎和视觉算子库。读取含训练记录的官方检查点时会用到 MMEngine。 |
