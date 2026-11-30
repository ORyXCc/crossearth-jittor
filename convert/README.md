# 权重转换

将原项目发布的 PyTorch 检查点转换成本仓库可直接加载的 `.pth` 文件。以下命令从仓库根目录运行。

## 安装转换环境

以下命令适用于 Linux x86-64。先创建独立环境，安装 Jittor、MMEngine、C++ 编译器和下载工具。

```bash
conda env create -f convert/environment.yml
conda activate crossearth-convert
```

然后任选一种 PyTorch。CPU 环境可直接运行 `conda install -c conda-forge pytorch-cpu`，GPU 环境可按显卡和驱动选择官方 CUDA 安装命令。两种版本都能转换。PyTorch 和 MMEngine 将权重读入 CPU 内存，Jittor 在 CPU 上回读并校验参数。[PyTorch 官方安装说明](https://pytorch.org/get-started/locally/)

| 环境 | 推荐安装命令（可复现版本） |
| --- | --- |
| CPU | `conda install -c conda-forge pytorch-cpu=2.5.1` |
| GPU（CUDA 12.1） | `python -m pip install torch==2.1.2 --index-url https://download.pytorch.org/whl/cu121` |

公共环境允许 Python 3.10 或 3.11。要复现表中组合，可将环境文件中的 Python 选为 `python=3.10`。两组验证均使用 NumPy 1.26.4、Jittor 1.3.11.0 和 MMEngine 0.10.7。

## CrossEarth

以 LoveDA 的 Rural → Urban 任务为例，下载作者发布的 `R2U.pth` 并转换。`--source` 指定下载的文件，`--output` 指定转换后权重的保存位置。[官方权重](https://huggingface.co/Cusyoung/CrossEarth/blob/main/R2U.pth)

```bash
hf download Cusyoung/CrossEarth R2U.pth --local-dir checkpoints/original
python -m convert --variant crossearth \
  --source checkpoints/original/R2U.pth --output checkpoints/loveda_r2u.pth
```

生成的 `checkpoints/loveda_r2u.pth` 可直接用于 Rural → Urban 推理和评测。[CrossEarth 使用说明](../crossearth/README.md)

## CrossEarth-SAR-L

VV → Full 的推理使用作者发布的下游任务权重。[官方任务权重](https://huggingface.co/conquer997/CrossEarth-SAR/blob/main/Unseen_Region_VV2F.pth)

```bash
hf download conquer997/CrossEarth-SAR Unseen_Region_VV2F.pth --local-dir checkpoints/original
python -m convert --variant crossearth_sar \
  --source checkpoints/original/Unseen_Region_VV2F.pth --output checkpoints/sar/vv2f.pth
```

### SAR 训练初始权重

下游微调从作者的持续预训练权重 `crossearthsar_vitl.pth` 开始。将输出保存到训练配置默认的路径后，即可在 Jittor 训练环境启动微调。[官方初始权重](https://huggingface.co/conquer997/CrossEarth-SAR/blob/main/crossearthsar_vitl.pth) · [SAR 训练说明](../crossearth-sar/README.md#训练)

```bash
hf download conquer997/CrossEarth-SAR crossearthsar_vitl.pth --local-dir checkpoints/original
python -m convert --variant crossearth_sar \
  --source checkpoints/original/crossearthsar_vitl.pth --output checkpoints/sar/cpt_model.pth
```

## Earth-Adapter 共享骨干

Earth-Adapter 和 CrossEarth-Gate 共用 DINOv2-L/16 骨干，只需转换一次。Earth-Adapter 的各任务权重见任务权重表。[官方骨干](https://huggingface.co/wsdwJohn1231/Earth-Adapter/blob/main/dinov2_converted.pth) · [Earth-Adapter 任务权重表](../docs/weights.md#earth-adapter-及共享骨干)

```bash
hf download wsdwJohn1231/Earth-Adapter dinov2_converted.pth --local-dir checkpoints/original
python -m convert --variant earth_patch16 \
  --source checkpoints/original/dinov2_converted.pth \
  --output earth-adapter/checkpoints/dinov2_earth_patch16.pth
```

标准 DINOv2 ViT-L/14 骨干（无 register tokens）使用 `--variant official_vitl14`。

## CrossEarth-Gate

以 Potsdam RGB → Vaihingen 为例，从作者的权重包中取出 `pr2vi.pth`，保留原文件名并放入 `checkpoints/original/`。用上一步生成的共享骨干转换并校验任务权重。[作者权重包](https://drive.google.com/file/d/1kttgCkPi5yy383upm6Hte9FnUqVcxNgD/view) · [Gate 使用说明](../crossearth-gate/README.md)

```bash
python -m convert --variant crossearth_gate \
  --source checkpoints/original/pr2vi.pth \
  --backbone earth-adapter/checkpoints/dinov2_earth_patch16.pth \
  --output checkpoints/gate/pr2vi.pth
```
