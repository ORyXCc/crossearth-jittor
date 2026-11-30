"""Segment an image with a Jittor CrossEarth checkpoint at native pixel resolution."""
import argparse
import json
from pathlib import Path

import jittor as jt
import numpy as np
from PIL import Image

from .cli import add_model_arguments, validate_backbone
from .models import load_model
from .tiles import normalize_rgb


def starts(length, crop, stride):
    """Anchor the last sliding window to the image edge, as in MMSeg."""
    end = max(length - crop, 0)
    return [min(i, end) for i in range(0, end + stride, stride)]


def predict(model, rgb, *, mean=(123.675, 116.28, 103.53), std=(58.395, 57.12, 57.375)):
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Expected an HWC image with three bands in model input order")
    size = model.tile_size
    stride = {512: 341, 1024: 683}[size]
    height, width = rgb.shape[:2]
    scores = np.zeros((model.num_classes, height, width), dtype=np.float32)
    with jt.no_grad():
        for y in starts(height, size, stride):
            for x in starts(width, size, stride):
                crop = rgb[y:y + size, x:x + size]
                h, w = crop.shape[:2]
                tile = normalize_rgb(crop, mean, std)
                if (h, w) != (size, size):
                    tile = np.pad(tile, ((0, 0), (0, 0), (0, size-h), (0, size-w)))
                output = model(jt.array(tile)).numpy()[0, :, :h, :w]
                if not np.isfinite(output).all():
                    raise ValueError(f"Non-finite scores in window at ({x}, {y})")
                scores[:, y:y+h, x:x+w] += output
    # All classes at a pixel have the same overlap count, so summing preserves the argmax.
    return scores.argmax(0).astype(np.uint8)


def main(variant=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_arguments(parser, variant)
    if variant == "earth_adapter":
        parser.add_argument("--config", required=True, type=Path, help="Earth-Adapter task JSON")
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="Output class-ID PNG")
    parser.add_argument("--label-offset", type=int, choices=(0, 1), default=0)
    args = parser.parse_args()
    validate_backbone(parser, args)
    inputs = (args.image, args.checkpoint, args.backbone, args.task_weights)
    if args.output.suffix.lower() != ".png" or any(
        args.output.resolve() == p.resolve() for p in inputs if p is not None
    ):
        parser.error("Choose a separate PNG output path")
    jt.flags.use_cuda = 1
    jt.flags.amp_level = 0
    jt.flags.use_tensorcore = 0
    with Image.open(args.image) as src:
        if src.mode == "L" and args.variant == "crossearth_sar":
            src = src.convert("RGB")
        if src.mode != "RGB":
            parser.error("Supply an 8-bit, three-band RGB image in the checkpoint's band order")
        rgb = np.array(src)
    cfg = json.loads(args.config.read_text()) if variant == "earth_adapter" else None
    normalization = {"mean": cfg["mean"], "std": cfg["std"]} if cfg is not None else {}
    with jt.no_grad():
        model = load_model(args.variant, args.checkpoint, args.backbone, config=cfg, task_weights=args.task_weights)
        mask = predict(model, rgb, **normalization)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mask + args.label_offset).save(args.output)
    print(args.output)
