# 权重下载

每项任务各用一个权重。CrossEarth 和 SAR-L 的权重内含骨干，Gate 和 Earth-Adapter 另需共享的 `dinov2_earth_patch16.pth`。下载后可从仓库根目录运行 `sha256sum --ignore-missing -c docs/SHA256SUMS` 核对已下载的文件。

## CrossEarth

保存目录为 `checkpoints/`。

| 文件 | Jittor 权重 |
|---|---|
| `loveda_r2u.pth` | [Hugging Face 下载](https://huggingface.co/OryXcc/CrossEarth-Jittor/resolve/ca2f509948eaaf51331fe1cbbb5427cec51172fa/loveda_r2u.pth) |
| `loveda_u2r.pth` | [Hugging Face 下载](https://huggingface.co/OryXcc/CrossEarth-Jittor/resolve/9e32c322846801224ed6e3d50615fa5e339ac4ed/loveda_u2r.pth) |
| `potsdam_irrg.pth` | [Hugging Face 下载](https://huggingface.co/OryXcc/CrossEarth-Jittor/resolve/ca2f509948eaaf51331fe1cbbb5427cec51172fa/potsdam_irrg.pth) |
| `potsdam_rgb.pth` | [Hugging Face 下载](https://huggingface.co/OryXcc/CrossEarth-Jittor/resolve/9e32c322846801224ed6e3d50615fa5e339ac4ed/potsdam_rgb.pth) |

## CrossEarth-SAR-L

保存目录为 `checkpoints/sar/`。

| 文件 | Jittor 权重 |
|---|---|
| `f2hh.pth` | [Hugging Face 下载](https://huggingface.co/OryXcc/CrossEarth-Jittor/resolve/9e32c322846801224ed6e3d50615fa5e339ac4ed/sar/f2hh.pth) |
| `f2vv.pth` | [Hugging Face 下载](https://huggingface.co/OryXcc/CrossEarth-Jittor/resolve/9e32c322846801224ed6e3d50615fa5e339ac4ed/sar/f2vv.pth) |
| `hh2f.pth` | [Hugging Face 下载](https://huggingface.co/OryXcc/CrossEarth-Jittor/resolve/9e32c322846801224ed6e3d50615fa5e339ac4ed/sar/hh2f.pth) |
| `vv2f.pth` | [Hugging Face 下载](https://huggingface.co/OryXcc/CrossEarth-Jittor/resolve/9e32c322846801224ed6e3d50615fa5e339ac4ed/sar/vv2f.pth) |

## CrossEarth-Gate

保存目录为 `checkpoints/gate/`。

| 文件 | Jittor 权重 |
|---|---|
| `pi2r.pth` | [Hugging Face 下载](https://huggingface.co/OryXcc/CrossEarth-Jittor/resolve/9e32c322846801224ed6e3d50615fa5e339ac4ed/gate/pi2r.pth) |
| `pr2r.pth` | [Hugging Face 下载](https://huggingface.co/OryXcc/CrossEarth-Jittor/resolve/9e32c322846801224ed6e3d50615fa5e339ac4ed/gate/pr2r.pth) |
| `pr2vi.pth` | [Hugging Face 下载](https://huggingface.co/OryXcc/CrossEarth-Jittor/resolve/9e32c322846801224ed6e3d50615fa5e339ac4ed/gate/pr2vi.pth) |
| `r2u.pth` | [Hugging Face 下载](https://huggingface.co/OryXcc/CrossEarth-Jittor/resolve/9e32c322846801224ed6e3d50615fa5e339ac4ed/gate/r2u.pth) |
| `subms.pth` | [Hugging Face 下载](https://huggingface.co/OryXcc/CrossEarth-Jittor/resolve/9e32c322846801224ed6e3d50615fa5e339ac4ed/gate/subms.pth) |
| `temms.pth` | [Hugging Face 下载](https://huggingface.co/OryXcc/CrossEarth-Jittor/resolve/9e32c322846801224ed6e3d50615fa5e339ac4ed/gate/temms.pth) |
| `troms.pth` | [Hugging Face 下载](https://huggingface.co/OryXcc/CrossEarth-Jittor/resolve/9e32c322846801224ed6e3d50615fa5e339ac4ed/gate/troms.pth) |
| `trorf.pth` | [Hugging Face 下载](https://huggingface.co/OryXcc/CrossEarth-Jittor/resolve/9e32c322846801224ed6e3d50615fa5e339ac4ed/gate/trorf.pth) |
| `u2r.pth` | [Hugging Face 下载](https://huggingface.co/OryXcc/CrossEarth-Jittor/resolve/9e32c322846801224ed6e3d50615fa5e339ac4ed/gate/u2r.pth) |
| `vi2pr.pth` | [Hugging Face 下载](https://huggingface.co/OryXcc/CrossEarth-Jittor/resolve/9e32c322846801224ed6e3d50615fa5e339ac4ed/gate/vi2pr.pth) |

## Earth-Adapter 及共享骨干

保存目录为 `earth-adapter/checkpoints/`。

| 文件 | Jittor 权重 |
|---|---|
| `da_p2v.pth` | [Hugging Face 下载](https://huggingface.co/OryXcc/Earth-Adapter-Jittor/resolve/24a6c60abed88e718a86cc70462664ef15b28208/da_p2v.pth) |
| `da_r2u.pth` | [Hugging Face 下载](https://huggingface.co/OryXcc/Earth-Adapter-Jittor/resolve/24a6c60abed88e718a86cc70462664ef15b28208/da_r2u.pth) |
| `da_u2r.pth` | [Hugging Face 下载](https://huggingface.co/OryXcc/Earth-Adapter-Jittor/resolve/24a6c60abed88e718a86cc70462664ef15b28208/da_u2r.pth) |
| `da_v2p.pth` | [Hugging Face 下载](https://huggingface.co/OryXcc/Earth-Adapter-Jittor/resolve/24a6c60abed88e718a86cc70462664ef15b28208/da_v2p.pth) |
| `dg_p2v.pth` | [Hugging Face 下载](https://huggingface.co/OryXcc/Earth-Adapter-Jittor/resolve/24a6c60abed88e718a86cc70462664ef15b28208/dg_p2v.pth) |
| `dg_r2u.pth` | [Hugging Face 下载](https://huggingface.co/OryXcc/Earth-Adapter-Jittor/resolve/24a6c60abed88e718a86cc70462664ef15b28208/dg_r2u.pth) |
| `dg_u2r.pth` | [Hugging Face 下载](https://huggingface.co/OryXcc/Earth-Adapter-Jittor/resolve/24a6c60abed88e718a86cc70462664ef15b28208/dg_u2r.pth) |
| `dg_v2p.pth` | [Hugging Face 下载](https://huggingface.co/OryXcc/Earth-Adapter-Jittor/resolve/24a6c60abed88e718a86cc70462664ef15b28208/dg_v2p.pth) |
| `dinov2_earth_patch16.pth` | [Hugging Face 下载](https://huggingface.co/OryXcc/Earth-Adapter-Jittor/resolve/24a6c60abed88e718a86cc70462664ef15b28208/dinov2_earth_patch16.pth) |

## 训练初始权重与产物

### 光学模型训练

CrossEarth、CrossEarth-Gate 和 Earth-Adapter 都从共享的 DINOv2-L/16 骨干开始训练。在仓库根目录下载一次即可。

```bash
hf download OryXcc/Earth-Adapter-Jittor dinov2_earth_patch16.pth --local-dir earth-adapter/checkpoints
```

### SAR 下游微调

在独立的 Conda 转换环境中，将官方持续预训练权重 `crossearthsar_vitl.pth` 转换为 `checkpoints/sar/cpt_model.pth`。这是 SAR 训练配置中 `backbone` 的默认路径。[安装转换环境](../convert/README.md#安装转换环境) · [下载与转换命令](../convert/README.md#sar-训练初始权重)

### 训练产物

本地训练流程使用 `latest.pkl` 续训。测试时，将最后保存或验证 mIoU 最高的任务权重与训练时的骨干配套使用。各项目 README 列出了对应的权重文件名。[训练索引](../README.md#训练)
