"""CrossEarth-Gate inference with a shared DINOv2 backbone and per-task adapters."""
from functools import partial

import jittor as jt
from jittor import nn

from crossearth_core.backbones.dino_layers import NestedVarBlock
from crossearth_core.backbones.moa_dino import EarthPatch16
from crossearth_core.decode_heads.mask2former import Mask2FormerHead
from crossearth_core.frequency import low_frequency_mask, split_frequencies
from crossearth_core.weights import check_tensors


class LoRAQKV(nn.Linear):
    def __init__(self, dim, rank):
        super().__init__(dim, 3 * dim)
        self.lora_A = jt.zeros((2 * rank, dim))
        self.lora_B = jt.zeros((2 * dim, rank))
        self.lora_scaling = jt.ones((1,))
        self.rank = rank
        self.dim = dim

    def execute(self, tokens):
        qkv = super().execute(tokens)
        reduced = nn.linear(tokens, self.lora_A)
        q = nn.linear(reduced[..., :self.rank], self.lora_B[:self.dim])
        v = nn.linear(reduced[..., self.rank:], self.lora_B[self.dim:])
        return qkv + jt.concat((q, jt.zeros_like(q), v), dim=-1) * self.lora_scaling


class Adapter(nn.Module):
    def __init__(self, dim, hidden, *, adaptformer=False):
        self.project_down = nn.Linear(dim, hidden)
        self.project_up = nn.Linear(hidden, dim)
        self.activation = nn.GELU() if adaptformer else nn.ReLU()
        self.dropout = nn.Dropout(0.1) if adaptformer else nn.Identity()
        self.scale = jt.ones((1,)) if adaptformer else None

    def execute(self, tokens):
        update = self.project_up(self.dropout(self.activation(self.project_down(tokens))))
        return update if self.scale is None else update * self.scale


class GateBlock(NestedVarBlock):
    def __init__(self, dim, adapter_dim, earth_dim, low_mask, **kwargs):
        super().__init__(dim=dim, **kwargs)
        self.attn.qkv = LoRAQKV(dim, adapter_dim)
        self.adapter1 = Adapter(dim, adapter_dim, adaptformer=True)
        self.adapter2 = Adapter(dim, earth_dim)
        self.adapter3 = Adapter(dim, earth_dim)
        self.adapter23 = Adapter(dim, earth_dim)
        self.adapter23_router = nn.Linear(dim, 3)
        self.adapter23_scale = jt.ones((1,))
        self._low_mask = low_mask

    def execute(self, tokens):
        tokens = tokens + self.ls1(self.attn(self.norm1(tokens)))
        tokens = tokens + self.ls2(self.mlp(self.norm2(tokens))) + self.adapter1(tokens)
        patches = tokens[:, 1:]
        low, high = split_frequencies(patches, self._low_mask)
        gate = self.adapter23_router(patches).softmax(-1)
        delta = (gate[:, :, :1] * self.adapter23(patches) + gate[:, :, 1:2] * self.adapter2(low)
                 + gate[:, :, 2:] * self.adapter3(high))
        return jt.concat((tokens[:, :1], patches + delta * self.adapter23_scale), dim=1)


class CrossEarthGate(nn.Module):
    tile_size = 512

    def __init__(self, num_classes, adapter_dim, earth_dim, cutoff_ratio):
        if not 0 <= cutoff_ratio <= 1:
            raise ValueError("Gate cutoff_ratio must lie between 0 and 1")
        self.num_classes = num_classes
        block = partial(GateBlock, adapter_dim=adapter_dim, earth_dim=earth_dim,
                        low_mask=low_frequency_mask(self.tile_size // 16, cutoff_ratio))
        self.backbone = EarthPatch16(block_fn=block)
        self.decode_head = Mask2FormerHead(num_classes)

    @classmethod
    def from_checkpoint(cls, path, backbone):
        payload = jt.load(str(path))
        task = payload["state_dict"]
        first = "backbone.blocks.0."
        model = cls(task["decode_head.cls_embed.weight"].shape[0] - 1,
                    task[first + "adapter1.project_down.weight"].shape[0],
                    task[first + "adapter2.project_down.weight"].shape[0], payload["cutoff_ratio"])
        shared = jt.load(str(backbone))
        expected_base = {k: v for k, v in model.backbone.state_dict().items()
                         if ".adapter" not in k and ".lora_" not in k}
        expected_task = {k: v for k, v in model.state_dict().items() if k.startswith("decode_head.")
                         or ".adapter" in k or ".lora_" in k or k.endswith(".attn.qkv.bias")}
        check_tensors(expected_base, shared)
        check_tensors(expected_task, task)
        # The upstream test runner initializes DINOv2 first, then loads the task.
        # Its trained QKV biases occur in both state dicts and must take precedence.
        params = {"backbone." + k: v for k, v in shared.items()}
        params.update(task)
        model.load_parameters(params)
        return model.eval()

    def execute(self, image):
        if tuple(image.shape[1:]) != (3, self.tile_size, self.tile_size):
            raise ValueError("CrossEarth-Gate expects normalized NCHW 512x512 tiles")
        return self.decode_head(self.backbone(image), output_size=image.shape[-2:])
