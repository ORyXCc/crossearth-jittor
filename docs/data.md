# 数据准备

## 评测数据

下表的目录均相对于仓库根目录。数据存放在其他磁盘时，可将评测命令的 `--data-root` 指向对应的解压目录。

| 适用模型 | 数据集与来源 | 准备方式 |
|---|---|---|
| CrossEarth | [ISPRS Vaihingen](https://www.isprs.org/resources/datasets/benchmarks/UrbanSemLab/Default.aspx) · [DGPF，Cramer（2010）](https://www.dgpf.de/pfg/2010/pfg2010_2_Cramer.pdf) | 下载 Vaihingen 航片及 `ground_truth_eroded_COMPLETE` 标签，用 [CrossEarth 配套脚本](https://github.com/VisionXLab/CrossEarth/blob/644a5a1b3c01b2e5531820b5291d4397597f75de/tools/dataset_converters/vaihingen.py) 生成 512×512 图块（`--clip_size 512 --stride_size 512`）。将输出目录作为 `data/Vaihingen`，包含 `img_dir/val`、`ann_dir/val`，各 398 张。两个 Potsdam 源域权重共用这套验证数据。 |
| CrossEarth | [LoveDA 官方 Val.zip](https://zenodo.org/records/5706578/files/Val.zip) · [Wang 等（2021）](https://zenodo.org/records/5706578) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | 解压后保留原始 1024×1024 PNG。将含 `images_png`、`masks_png` 的 Urban 和 Rural 目录分别用于 R2U（677 张）和 U2R（992 张）。示例路径为 `data/LoveDA/Val/Urban` 和 `data/LoveDA/Val/Rural`。 |
| Earth-Adapter、CrossEarth-Gate（DA） | [作者发布的 ISPRS Potsdam、ISPRS Vaihingen、LoveDA 图块](https://huggingface.co/datasets/wsdwJohn1231/Geo_dataset) · [原项目备用下载](https://drive.google.com/drive/folders/1mybm0u8TWV25xG4b0nN-ehIMse84j9XK?usp=sharing) | 将 `potsdamRGB`、`vaihingen`、`loveda_uda` 放到 `data/Geo_dataset/` 下。使用原项目保留边界的 ISPRS 标签，以及 512×512 的 LoveDA 验证图块（Urban 2708 张、Rural 3968 张）。 |
| CrossEarth-SAR-L | [AIR-PolSAR-Seg-2.0 官方基准压缩包](https://huggingface.co/datasets/conquer997/CrossEarth-SAR-Benchmarks/resolve/04ff4de9d206cc0e361b8d82f375645e5e950a7f/AIR-PolarSAR-Seg-2.0.zip) · [王智睿等（2025）](https://doi.org/10.12000/JR24237) | 使用解压得到的 `testdata/val` 作为数据根，每个极化方向 309 张。保留 `image_RGB`、`image_vv`、`image_hh` 和 `gt` 目录。 |
| CrossEarth-Gate（DG） | [CASID 作者发布页](https://github.com/Linwei-Chen/CASID) · [RescueNet 官方数据](https://doi.org/10.6084/m9.figshare.c.6647354.v1) · [ISPRS Potsdam](https://www.isprs.org/resources/datasets/benchmarks/UrbanSemLab/Default.aspx) | 数据组织和标签映射遵循 [CrossEarth-Gate 原项目说明](https://github.com/ShileiCao/CrossEarth-Gate#-dataset-preparation)。六个 DG 权重的整集指标待评测。 |

## 训练数据

准备 512×512 图块，每个影像和标签使用相同文件名。下表的影像、标签路径均相对于该行的 `--data-root`。只迁移整个数据集时，修改命令中的 `--data-root` 即可。若调整划分或目录结构，同时更新任务 JSON 的 `images`、`masks` 和 `tiles`。

| 项目与划分 | `--data-root` | 影像目录 | 标签目录 | 图块数 |
| --- | --- | --- | --- | ---: |
| CrossEarth · Potsdam RGB 训练 | `data` | `Geo_dataset/potsdamRGB/img_dir/train` | `Geo_dataset/potsdamRGB/ann_dir/train` | 3,456 |
| CrossEarth · Vaihingen 验证 | `data` | `Vaihingen/img_dir/val` | `Vaihingen/ann_dir/val` | 398 |
| Gate、Earth-Adapter · Potsdam RGB 训练 | `data/Geo_dataset` | `potsdamRGB/img_dir/train` | `potsdamRGB/ann_dir/train` | 3,456 |
| Gate · Vaihingen 目标域训练 | `data/Geo_dataset` | `vaihingen/img_dir/train` | `vaihingen/ann_dir/train` | 344 |
| Gate、Earth-Adapter · Vaihingen 验证 | `data/Geo_dataset` | `vaihingen/img_dir/val` | `vaihingen/ann_dir/val` | 398 |
| SAR-L · VV 训练 | `data/AIR-PolarSAR-Seg-2.0` | `traindata/train/image_vv` | `traindata/train/gt` | 1,233 |
| SAR-L · Full 验证 | `data/AIR-PolarSAR-Seg-2.0` | `testdata/val/image_RGB` | `testdata/val/gt` | 309 |

光学图块为 PNG，标签 1–6 映射到六个类别，0 和 255 忽略。CrossEarth 使用去边界的 Vaihingen 标签。Gate 与 Earth-Adapter 使用 Geo_dataset 的保留边界标签。SAR 图块为 `.tiff`，标签 0–5 直接对应六个类别，255 忽略。
