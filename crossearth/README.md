# CrossEarth、CrossEarth-SAR-L 和 CrossEarth-Gate

从仓库根目录运行。先按[数据说明](../docs/data.md)准备目标域，按[权重表](../docs/weights.md)保存文件。

## CrossEarth

以下示例评测 LoveDA Rural → Urban。换方向时同时替换权重、配置和数据根。

```bash
python -m crossearth.evaluate --checkpoint checkpoints/loveda_r2u.pth \
  --config crossearth/configs/loveda_r2u.json --data-root data/LoveDA/Val/Urban
```

| 方向 | checkpoints 下的权重 | crossearth/configs 下的配置 | 数据根 |
|---|---|---|---|
| P(i)2V | potsdam_irrg.pth | potsdam_irrg_to_vaihingen.json | data/Vaihingen |
| P(r)2V | potsdam_rgb.pth | potsdam_irrg_to_vaihingen.json | data/Vaihingen |
| R2U | loveda_r2u.pth | loveda_r2u.json | data/LoveDA/Val/Urban |
| U2R | loveda_u2r.pth | loveda_u2r.json | data/LoveDA/Val/Rural |

## CrossEarth-SAR-L

```bash
python -m crossearth.evaluate --variant crossearth_sar \
  --checkpoint checkpoints/sar/vv2f.pth --config crossearth/configs/sar_airpolsar_rgb.json \
  --data-root data/AIR-PolarSAR-Seg-2.0/testdata/val
```

VV2F 和 HH2F 使用全极化目标输入及 `sar_airpolsar_rgb.json`。F2VV 和 F2HH 分别使用 `sar_airpolsar_vv.json` 和 `sar_airpolsar_hh.json`。每个方向选择同名小写任务权重。

## CrossEarth-Gate

```bash
python -m crossearth.evaluate --variant crossearth_gate \
  --checkpoint checkpoints/gate/pr2vi.pth \
  --backbone earth-adapter/checkpoints/dinov2_earth_patch16.pth \
  --config earth-adapter/configs/DA/dinov2/earth_adapter/pr2vi.json \
  --data-root data/Geo_dataset
```

四项 DA 任务的文件名分别是 `pr2vi`、`vi2pr`、`r2u` 和 `u2r`。权重与配置使用相同的任务名，共享骨干相同。

## 单图推理

```bash
python -m crossearth.predict --checkpoint checkpoints/loveda_r2u.pth \
  --image image.png --output work_dirs/mask.png
```

SAR 和 Gate 使用与评测一致的 `--variant`、`--checkpoint` 和骨干参数。输入波段顺序应与训练数据一致。输出为原图大小的类别 ID 图，默认从 0 编号；需要从 1 编号时使用 `--label-offset 1`。评测支持用 `--output` 保存指标 JSON，用 `--pred-dir` 保存预测 PNG。
