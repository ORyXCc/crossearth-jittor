"""Earth's bare patch-16 DINOv2 backbone with its four segmentation features."""
from functools import partial

from jittor import nn

from .dino_v2 import DinoVisionTransformer
from .dino_layers import MemEffAttention, NestedVarBlock

BLOCKS = (7, 11, 15, 23)


def pyramid(maps):
    fine, medium, native, coarse = maps
    # With a fixed 0.5 scale PyTorch drops a trailing odd row/column.
    # Give Jittor an even input so it uses the same half-pixel coordinates.
    h, w = coarse.shape[-2:]
    coarse = coarse[:, :, :h//2*2, :w//2*2]
    return [
        nn.interpolate(fine, scale_factor=4, mode="bilinear", align_corners=False),
        nn.interpolate(medium, scale_factor=2, mode="bilinear", align_corners=False),
        native,
        nn.interpolate(coarse, scale_factor=0.5, mode="bilinear", align_corners=False),
    ]


class EarthPatch16(DinoVisionTransformer):
    def __init__(self, img_size=512, *, block_fn=NestedVarBlock):
        super().__init__(img_size=img_size, patch_size=16, embed_dim=1024, depth=24,
                         num_heads=16, mlp_ratio=4, init_values=1e-5, block_chunks=0,
                         ffn_layer="mlp", num_register_tokens=0,
                         block_fn=partial(block_fn, attn_class=MemEffAttention))

    def forward_features(self, x, masks=None, *, block_outputs=None, adapter=None):
        batch, _, h, w = x.shape
        tokens = self.prepare_tokens_with_masks(x, masks)
        maps = []
        for idx, block in enumerate(self.blocks):
            tokens = block(tokens)
            if adapter is not None:
                tokens = adapter(tokens, idx)
            if idx in BLOCKS:
                if block_outputs is not None:
                    block_outputs[idx] = tokens
                patches = tokens[:, 1:, :].transpose(1, 2)
                maps.append(patches.reshape(batch, self.embed_dim, h // self.patch_size, w // self.patch_size))
        return maps

    def execute(self, x, masks=None, *, block_outputs=None, adapter=None):
        return pyramid(self.forward_features(x, masks, block_outputs=block_outputs, adapter=adapter))

