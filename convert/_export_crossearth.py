"""PyTorch-side extraction of inference parameters from trusted CrossEarth weights."""
import argparse
from collections.abc import Mapping
from pathlib import Path

import torch

from _export import save_plain_tensors


def read_state(path, *, weights_only):
    payload = torch.load(path, map_location="cpu", weights_only=weights_only)
    if not isinstance(payload, Mapping):
        raise ValueError(f"Expected a parameter dictionary in {path}")
    state = payload.get("state_dict", payload)
    if not isinstance(state, Mapping) or not state:
        raise ValueError(f"Empty or invalid state dictionary in {path}")
    if all(key.startswith("module.") for key in state):
        state = {key[7:]: value for key, value in state.items()}
    return state


def export(source, output, backbone=None, *, variant="crossearth", cutoff_ratio=None):
    # Official training checkpoints also pickle MMEngine HistoryBuffer metadata.
    state = read_state(source, weights_only=False)
    if variant == "crossearth_sar":
        if "backbone.blocks.0.mlp.experts.0.fc1.weight" not in state:
            raise ValueError("Expected a CrossEarth-SAR segmentation checkpoint with MoE experts")
        # last_aux_loss is a scalar training statistic in each expert router.
        params = {k: v for k, v in state.items() if not k.endswith(".mlp.last_aux_loss")}
        save_plain_tensors(params, output)
        return
    if variant == "crossearth_gate":
        if "backbone.blocks.0.attn.qkv.lora_scaling" not in state:
            raise ValueError("Expected CrossEarth-Gate task weights with QKV LoRA")
        if cutoff_ratio is None:
            # The ten released task files have no config metadata. Two DA
            # configs override the upstream default frequency cutoff.
            task = Path(source).stem.lower()
            if task in ("u2r", "vi2pr"):
                cutoff_ratio = 0.2
            elif task in ("pr2vi", "r2u", "pi2r", "pr2r", "subms", "temms", "troms", "trorf"):
                cutoff_ratio = 0.3
            else:
                raise ValueError("Unknown Gate task filename; pass --cutoff-ratio from its training config")
        if not 0 <= cutoff_ratio <= 1:
            raise ValueError("Gate cutoff_ratio must lie between 0 and 1")
        params = {k: v.reshape(1) if v.ndim == 0 else v for k, v in state.items()}
        save_plain_tensors(params, output, metadata={"cutoff_ratio": cutoff_ratio})
        return
    omitted = ("augmentor.", "task_head.", "backbone.reins.high_extractor.")
    params = {k: v for k, v in state.items() if not k.startswith(omitted)}
    if "backbone.reins.learnable_tokens_a" not in params or "decode_head.querys2feat.weight" not in params:
        raise ValueError("Expected CrossEarth DINOv2-LoRAReins task weights; inspect the checkpoint architecture")
    if backbone is not None:
        for key, value in read_state(backbone, weights_only=True).items():
            name = "backbone." + key.removeprefix("backbone.")
            if name in params and not torch.equal(value, params[name]):
                raise ValueError(f"Conflicting task and backbone values for {name}")
            params.setdefault(name, value)
    if "backbone.pos_embed" not in params:
        raise ValueError("Missing backbone; supply --backbone with the matching dinov2_converted*.pth")
    # Jittor represents a scalar parameter as a length-one Var.
    scale = "backbone.reins.scale"
    if scale in params and params[scale].ndim == 0:
        params[scale] = params[scale].reshape(1)
    save_plain_tensors(params, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source")
    parser.add_argument("output")
    parser.add_argument("backbone", nargs="?")
    parser.add_argument("--variant", choices=("crossearth", "crossearth_sar", "crossearth_gate"),
                        default="crossearth")
    parser.add_argument("--cutoff-ratio", type=float)
    export(**vars(parser.parse_args()))
