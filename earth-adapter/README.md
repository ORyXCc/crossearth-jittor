# Earth-Adapter

## 环境配置

准备 Python 3.10 和支持 CUDA 的 NVIDIA GPU，确保 `nvcc` 可用。从仓库根目录进入 `earth-adapter/`，后续命令均在该目录执行。

```bash
cd earth-adapter
python -m pip install -r ../requirements.txt 'huggingface_hub>=0.34'
export NVCC_PREPEND_FLAGS="--pre-include=array ${NVCC_PREPEND_FLAGS:-}"
```

## 下载权重

以 DG Potsdam → Vaihingen 为例，下载共享骨干与任务权重。

```bash
hf download OryXcc/Earth-Adapter-Jittor dinov2_earth_patch16.pth dg_p2v.pth --local-dir checkpoints
```

[全部 Jittor 权重](https://huggingface.co/OryXcc/Earth-Adapter-Jittor) · [原项目数据准备说明](https://github.com/VisionXLab/Earth-Adapter#-dataset-preparation)

## 单图推理

将下例中的 `image.png` 替换为一张 512×512 三通道影像的路径，运行后得到类别 ID 图 `mask.png`。

```bash
python - <<'PY'
import json
from pathlib import Path
import jittor as jt
import numpy as np
from PIL import Image
from earth_adapter.datasets.tiles import normalize_rgb
from earth_adapter.models.segmentors.earth_adapter import EarthSegmenter

jt.flags.use_cuda = 1
cfg = json.loads(Path("configs/DG/dinov2/earth_adapter/pr2vi.json").read_text())
with Image.open("image.png") as image:
    x = normalize_rgb(np.asarray(image.convert("RGB")), cfg["mean"], cfg["std"])
with jt.no_grad():
    model = EarthSegmenter(cfg, "checkpoints").eval()
    mask = model(jt.array(x)).numpy()[0].argmax(0).astype("uint8")
Image.fromarray(mask).save("mask.png")
PY
```

## 完整评测

先按[数据说明](../docs/data.md)下载作者提供的 512×512 验证图块，并将[共享骨干和任务权重](../docs/weights.md)放入本目录的 `checkpoints/`。在 `earth-adapter/` 下运行以下命令。

```bash
python tools/test.py configs/DG/dinov2/earth_adapter/pr2vi.json --data-root ../data/Geo_dataset
```

选择 DA 或 DG 配置目录，任务名为 `pr2vi`、`vi2pr`、`r2u`、`u2r`。前两项分别使用对应设置的 `p2v` 和 `v2p` 权重，完整文件名见权重表。
