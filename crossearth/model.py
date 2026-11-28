"""CrossEarth's released DINOv2-L/16, LoRAReins and ReinMask2Former inference network."""
from pathlib import Path

import jittor as jt
from jittor import nn

from crossearth_core.backbones.moa_dino import EarthPatch16
from crossearth_core.decode_heads.mask2former import Mask2FormerHead
from crossearth_core.weights import check_state


class LoRAReins(nn.Module):
    def __init__(self):
        self.learnable_tokens_a = jt.zeros((24, 100, 16))
        self.learnable_tokens_b = jt.zeros((24, 16, 1024))
        self.scale = jt.ones((1,))
        self.mlp_token2feat = nn.Linear(1024, 1024)
        self.mlp_delta_f = nn.Linear(1024, 1024)
        self.transform = nn.Linear(1024, 256)
        self.merge = nn.Linear(768, 256)

    def queries(self):
        tokens = jt.bmm(self.learnable_tokens_a, self.learnable_tokens_b)
        layers = self.transform(tokens)
        # Pool over the 24 blocks; keep max, mean, last adjacent per channel.
        pooled = jt.stack((layers.max(0), layers.mean(0), layers[-1]), dim=-1)
        return self.merge(pooled.reshape(100, 768))

    def execute(self, sequence, layer):
        tokens = self.learnable_tokens_a[layer] @ self.learnable_tokens_b[layer]
        patches = sequence[:, 1:]
        attention = ((patches @ tokens.transpose(0, 1)) * (1024 ** -0.5)).softmax(-1)
        update = attention[:, :, 1:] @ self.mlp_token2feat(tokens[1:])
        patches = patches + self.scale * self.mlp_delta_f(patches + update)
        return jt.concat((sequence[:, :1], patches), dim=1)


class CrossEarth(nn.Module):
    def __init__(self, tile_size, num_classes):
        self.tile_size = tile_size
        self.num_classes = num_classes
        self.backbone = EarthPatch16(img_size=tile_size)
        self.backbone.reins = LoRAReins()
        self.decode_head = Mask2FormerHead(num_classes, linked_queries=True)

    @classmethod
    def from_state(cls, state):
        required = ("backbone.pos_embed", "backbone.reins.learnable_tokens_a",
                    "decode_head.cls_embed.weight", "decode_head.querys2feat.weight")
        if any(key not in state for key in required):
            raise ValueError("Expected a complete CrossEarth DINOv2-L/16 + LoRAReins checkpoint")
        positions = tuple(state["backbone.pos_embed"].shape)
        sizes = {(1, 1025, 1024): 512, (1, 4097, 1024): 1024}
        if positions not in sizes:
            raise ValueError(f"Unsupported CrossEarth position embedding shape {positions}")
        classes = state["decode_head.cls_embed.weight"].shape[0] - 1
        if classes < 1:
            raise ValueError("Expected a classifier including the no-object class")
        model = cls(sizes[positions], classes)
        check_state(model, state)
        model.load_parameters(state)
        return model.eval()

    @classmethod
    def from_checkpoint(cls, path):
        return cls.from_state(jt.load(str(Path(path))))

    def execute(self, image):
        if tuple(image.shape[1:]) != (3, self.tile_size, self.tile_size):
            raise ValueError(f"Expected normalized NCHW input with tile size {self.tile_size}")
        reins = self.backbone.reins
        maps = self.backbone(image, adapter=reins)
        return self.decode_head(maps, output_size=image.shape[-2:], query_embed=reins.queries())
