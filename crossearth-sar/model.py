"""Released CrossEarth-SAR-L segmentation model with SAR-guided top-1 experts."""
from functools import partial

import jittor as jt
from jittor import nn

from crossearth_core.backbones.dino_layers import Mlp, NestedVarBlock
from crossearth_core.backbones.moa_dino import EarthPatch16
from crossearth_core.decode_heads.mask2former import Mask2FormerHead
from crossearth_core.weights import check_state


def sar_descriptor(image):
    """Orientation entropy (over the batch), ENL and roughness, as in the SAR backbone."""
    mean = jt.array([0.485, 0.456, 0.406]).reshape(1, 3, 1, 1)
    std = jt.array([0.229, 0.224, 0.225]).reshape(1, 3, 1, 1)
    intensity = (image * std + mean).clamp(0, 1).mean(1, keepdims=True).abs()
    log_i = (1.0 + intensity.float64()).log().float32()
    sobel = jt.array([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]])
    gx = nn.conv2d(log_i, sobel.reshape(1, 1, 3, 3), padding=1)
    gy = nn.conv2d(log_i, sobel.transpose(0, 1).reshape(1, 1, 3, 3), padding=1)
    angles = jt.atan2(gy, gx).flatten()
    hist = jt.histc(angles, bins=8, min=-3.14, max=3.14)
    p = hist / (hist.sum() + 1e-6)
    entropy = -(p * (p + 1e-6).log()).sum()
    spatial_dims = (2, 3)
    deviation = jt.var(log_i, dims=spatial_dims, unbiased=True).sqrt()
    enl = (log_i.mean(spatial_dims) / (deviation + 1e-6)).sqr()
    pooled = nn.avg_pool2d(log_i, kernel_size=7, stride=7)
    roughness = jt.var(pooled, dims=spatial_dims, unbiased=True)
    return jt.concat((entropy.reshape(1, 1).expand(image.shape[0], 1), enl, roughness), dim=1)


class SARExperts(nn.Module):
    def __init__(self, in_features, hidden_features, num_experts, **kwargs):
        self.experts = nn.ModuleList([
            Mlp(in_features, hidden_features, **kwargs) for _ in range(num_experts)
        ])
        self.router = nn.Linear(in_features + 3, num_experts)

    def execute(self, tokens, descriptor):
        batch, count, channels = tokens.shape
        guide = descriptor.unsqueeze(1).expand(batch, count, 3)
        probs = self.router(jt.concat((tokens, guide), dim=-1)).softmax(-1)
        indices, weights = jt.argmax(probs.reshape(-1, len(self.experts)), dim=1)
        flat = tokens.reshape(-1, channels)
        out = jt.zeros_like(flat)
        for index, expert in enumerate(self.experts):
            rows = jt.where(indices == index)[0]
            if rows.shape[0]:
                out[rows] = expert(flat[rows]) * weights[rows].unsqueeze(1)
        return out.reshape(batch, count, channels)


class SARBlock(NestedVarBlock):
    def __init__(self, *, num_experts, ffn_layer, **kwargs):
        super().__init__(ffn_layer=partial(SARExperts, num_experts=num_experts), **kwargs)

    def execute(self, tokens, descriptor):
        tokens = tokens + self.ls1(self.attn(self.norm1(tokens)))
        return tokens + self.ls2(self.mlp(self.norm2(tokens), descriptor))


class SARBackbone(EarthPatch16):
    def __init__(self, num_experts):
        super().__init__(block_fn=partial(SARBlock, num_experts=num_experts))

    def execute(self, image):
        descriptor = sar_descriptor(image)
        tokens = self.prepare_tokens_with_masks(image)
        maps = {}
        # The released forward overwrites pyramid levels 1 and 3 with resizings
        # of the already upsampled level 0. Only blocks 7 and 15 reach the head.
        for i, block in enumerate(self.blocks):
            tokens = block(tokens, descriptor)
            if i in (7, 15):
                maps[i] = tokens[:, 1:].transpose(1, 2).reshape(image.shape[0], 1024, 32, 32)
            if i == 15:
                break
        fine = nn.interpolate(maps[7], scale_factor=4, mode="bilinear", align_corners=False)
        return [
            fine, nn.interpolate(fine, scale_factor=2, mode="bilinear", align_corners=False),
            maps[15], nn.interpolate(fine, scale_factor=0.5, mode="bilinear", align_corners=False),
        ]


class CrossEarthSAR(nn.Module):
    tile_size = 512

    def __init__(self, num_classes, num_experts):
        self.num_classes = num_classes
        self.backbone = SARBackbone(num_experts)
        self.decode_head = Mask2FormerHead(num_classes)

    @classmethod
    def from_checkpoint(cls, path):
        state = jt.load(str(path))
        classifier = state["decode_head.cls_embed.weight"]
        router = state["backbone.blocks.0.mlp.router.weight"]
        model = cls(classifier.shape[0] - 1, router.shape[0])
        check_state(model, state)
        model.load_parameters(state)
        return model.eval()

    def execute(self, image):
        if tuple(image.shape[1:]) != (3, self.tile_size, self.tile_size):
            raise ValueError("CrossEarth-SAR-L expects normalized NCHW 512x512 tiles")
        return self.decode_head(self.backbone(image), output_size=image.shape[-2:])
