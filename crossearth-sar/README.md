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
