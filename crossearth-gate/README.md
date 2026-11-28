# CrossEarth-Gate

在仓库根目录运行。以域适应（DA）的 Potsdam RGB → Vaihingen 为例。[安装](../README.md#install) · [数据准备](../docs/data.md) · [全部权重](../docs/weights.md#crossearth-gate)

```bash
hf download OryXcc/CrossEarth-Jittor gate/pr2vi.pth --local-dir checkpoints
hf download OryXcc/Earth-Adapter-Jittor dinov2_earth_patch16.pth --local-dir earth-adapter/checkpoints
```

## 单图推理

```bash
python -m crossearth-gate.predict --checkpoint checkpoints/gate/pr2vi.pth \
  --backbone earth-adapter/checkpoints/dinov2_earth_patch16.pth \
  --image data/Geo_dataset/vaihingen/img_dir/val/area10_0_2045_512_2557.png \
  --output work_dirs/gate_pr2vi.png
```

## 评测

```bash
python -m crossearth-gate.evaluate --checkpoint checkpoints/gate/pr2vi.pth \
  --backbone earth-adapter/checkpoints/dinov2_earth_patch16.pth \
  --config crossearth-gate/configs/DA/pr2vi.json --data-root data/Geo_dataset \
  --output work_dirs/gate_pr2vi.json
```

| DA 方向 | 权重 | 配置 |
| --- | --- | --- |
| Potsdam RGB → Vaihingen | `pr2vi.pth` | [pr2vi.json](configs/DA/pr2vi.json) |
| Vaihingen → Potsdam RGB | `vi2pr.pth` | [vi2pr.json](configs/DA/vi2pr.json) |
| Rural → Urban | `r2u.pth` | [r2u.json](configs/DA/r2u.json) |
| Urban → Rural | `u2r.pth` | [u2r.json](configs/DA/u2r.json) |
