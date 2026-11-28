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
