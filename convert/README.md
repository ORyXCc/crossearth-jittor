# 权重转换

在仓库根目录用 Jittor 环境运行 `python -m convert`。`--torch-python` 指向读取原始权重的 PyTorch 解释器。转换 CrossEarth 官方训练检查点时，该解释器还需安装 MMEngine。

| `--variant` | 转换对象 |
|---|---|
| `crossearth` | CrossEarth DINOv2-Rein 整模型 |
| `crossearth_sar` | CrossEarth-SAR-L 分割模型，包含 SAR 引导的混合专家骨干和 Mask2Former |
| `crossearth_gate` | CrossEarth-Gate 任务参数和频域截止比例，配合共享的 `earth_patch16` 骨干使用 |
| `earth_patch16` | Earth-Adapter 的 DINOv2-L/16 共享骨干 |
| `official_vitl14` | 官方 DINOv2 ViT-L/14 骨干（无 register tokens） |

## 使用示例

下载 CrossEarth 原始权重 `R2U.pth`，放入 `checkpoints/original/`，然后运行以下命令。[CrossEarth 原始权重](https://huggingface.co/Cusyoung/CrossEarth) · [Earth-Adapter 原始骨干](https://huggingface.co/wsdwJohn1231/Earth-Adapter)

```bash
python -m convert --variant crossearth \
  --source checkpoints/original/R2U.pth --output checkpoints/loveda_r2u.pth \
  --torch-python /path/to/torch-env/bin/python
```

如果 CrossEarth 任务文件只包含 Reins 和分割头，追加 `--backbone /path/to/backbone.pth` 传入配套骨干。转换 Earth-Adapter 共享骨干也可以直接调用 Python 函数。

```python
from convert import convert_dinov2

convert_dinov2(
    source="/path/to/dinov2_converted.pth",
    output="earth-adapter/checkpoints/dinov2_earth_patch16.pth",
    variant="earth_patch16",
    torch_python="/path/to/torch-env/bin/python",
)
```

## 转换 CrossEarth-SAR-L 和 CrossEarth-Gate

在 Jittor 仓库根目录运行。将下例的 TORCH_PY 改为本地 PyTorch 解释器路径，原始检查点保存到 checkpoints/original/。仅转换来源可信的文件。SAR 的源文件含有 MMEngine 训练元数据。

```bash
TORCH_PY=/path/to/torch-env/bin/python
python -m convert --variant crossearth_sar \
  --source checkpoints/original/Unseen_Region_VV2F.pth \
  --output checkpoints/sar/vv2f.pth --torch-python "$TORCH_PY"

python -m convert --variant crossearth_gate \
  --source checkpoints/original/pr2vi.pth \
  --backbone earth-adapter/checkpoints/dinov2_earth_patch16.pth \
  --output checkpoints/gate/pr2vi.pth --torch-python "$TORCH_PY"
```

SAR 输出包含完整推理参数。Gate 各任务共享一个骨干。如需从头生成该骨干，使用相同的 `--torch-python` 运行以下命令。

```bash
python -m convert --variant earth_patch16 \
  --source checkpoints/original/dinov2_converted.pth \
  --output checkpoints/gate/dinov2_earth_patch16.pth --torch-python "$TORCH_PY"
```

使用新生成的骨干时，将 Gate 转换和推理命令中的 `--backbone` 指向该文件。Gate 官方权重没有保存频域截止比例。转换器按原任务文件名读取对应设置，`u2r`、`vi2pr` 使用 0.2，其余八项使用 0.3，并将比例写入输出。自定义文件名可通过 `--cutoff-ratio` 指定训练配置中的数值。每次转换都会回读导出文件核对张量值，再以相应 Jittor 模型检查键名、形状和数据类型，通过后写入目标路径。
