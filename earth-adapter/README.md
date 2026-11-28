# Earth-Adapter

在仓库根目录运行。以域泛化（DG）的 Potsdam RGB → Vaihingen 为例。[安装](../README.md#install) · [数据准备](../docs/data.md) · [全部权重](../docs/weights.md#earth-adapter-及共享骨干)

```bash
hf download OryXcc/Earth-Adapter-Jittor dinov2_earth_patch16.pth dg_p2v.pth \
  --local-dir earth-adapter/checkpoints
```

## 单图推理

```bash
python -m earth-adapter.predict --config earth-adapter/configs/DG/dinov2/earth_adapter/pr2vi.json \
  --image data/Geo_dataset/vaihingen/img_dir/val/area10_0_2045_512_2557.png \
  --output work_dirs/earth_adapter_dg_pr2vi.png
```

## 评测

```bash
python -m earth-adapter.evaluate --config earth-adapter/configs/DG/dinov2/earth_adapter/pr2vi.json \
  --data-root data/Geo_dataset --output work_dirs/earth_adapter_dg_pr2vi.json
```

| 方向 | DA 配置与权重 | DG 配置与权重 |
| --- | --- | --- |
| Potsdam RGB → Vaihingen | [pr2vi.json](configs/DA/dinov2/earth_adapter/pr2vi.json) · `da_p2v.pth` | [pr2vi.json](configs/DG/dinov2/earth_adapter/pr2vi.json) · `dg_p2v.pth` |
| Vaihingen → Potsdam RGB | [vi2pr.json](configs/DA/dinov2/earth_adapter/vi2pr.json) · `da_v2p.pth` | [vi2pr.json](configs/DG/dinov2/earth_adapter/vi2pr.json) · `dg_v2p.pth` |
| Rural → Urban | [r2u.json](configs/DA/dinov2/earth_adapter/r2u.json) · `da_r2u.pth` | [r2u.json](configs/DG/dinov2/earth_adapter/r2u.json) · `dg_r2u.pth` |
| Urban → Rural | [u2r.json](configs/DA/dinov2/earth_adapter/u2r.json) · `da_u2r.pth` | [u2r.json](configs/DG/dinov2/earth_adapter/u2r.json) · `dg_u2r.pth` |
