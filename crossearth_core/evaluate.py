"""Evaluate a Jittor CrossEarth checkpoint on a configured split of labelled tiles."""
import argparse
import json
from pathlib import Path

import jittor as jt
import numpy as np
from PIL import Image

from .cli import ROOT, add_model_arguments, validate_backbone
from .models import load_model
from .tiles import load_tile, validation_tiles


def evaluate(checkpoint, data_root, config, pred_dir=None, *, variant="crossearth", backbone=None, task_weights=None):
    images = data_root / config["images"]
    if pred_dir and pred_dir.resolve() in (images.resolve(), (data_root / config["masks"]).resolve()):
        raise ValueError("Use a prediction directory separate from the images and annotations")
    pairs = list(validation_tiles(data_root, config))
    with jt.no_grad():
        model = load_model(variant, checkpoint, backbone, config=config, task_weights=task_weights)
    return evaluate_model(model, pairs, config, pred_dir=pred_dir, image_root=images)


def evaluate_model(model, pairs, config, *, pred_dir=None, image_root=None):
    """Evaluate a loaded model on the selected pairs in the dataset's class order."""
    if not pairs:
        raise ValueError("Empty evaluation split")
    classes = config["classes"]
    n = len(classes)
    if (model.tile_size, model.num_classes) != (config.get("tile_size", 512), n):
        raise ValueError("Dataset tile size or class count does not match the checkpoint")
    hist = np.zeros((n, n), dtype=np.int64)
    with jt.no_grad():
        model.eval()
        for i, (image, mask) in enumerate(pairs, 1):
            tile, label = load_tile(image, mask, config)
            scores = model(jt.array(tile)).numpy()
            if scores.shape != (1, n, model.tile_size, model.tile_size) or not np.isfinite(scores).all():
                raise ValueError(f"Invalid segmentation scores for {image}")
            pred = scores[0].argmax(0)
            valid = label != 255
            ids = label[valid].astype(np.int64) * n + pred[valid]
            hist += np.bincount(ids, minlength=n * n).reshape(n, n)
            if pred_dir:
                target = (pred_dir / image.relative_to(image_root)).with_suffix(".png")
                target.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray((pred + int(config.get("reduce_zero_label", True))).astype(np.uint8)).save(target)
            if i % 100 == 0:
                print(f"{i}/{len(pairs)}", flush=True)
    valid_pixels = int(hist.sum())
    if valid_pixels == 0:
        raise ValueError("No labelled pixels in the evaluation split")
    intersection = hist.diagonal()
    union = hist.sum(0) + hist.sum(1) - intersection
    with np.errstate(invalid="ignore", divide="ignore"):
        iou = 100 * intersection / union
        accuracy = 100 * intersection / hist.sum(1)
    return dict(images=len(pairs), valid_pixels=valid_pixels, mIoU=float(np.nanmean(iou)),
                mAcc=float(np.nanmean(accuracy)), aAcc=100 * int(intersection.sum()) / valid_pixels,
                class_IoU={k: float(v) if np.isfinite(v) else None for k, v in zip(classes, iou)},
                confusion_matrix=hist.tolist())


def main(variant=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_arguments(parser, variant)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--config", type=Path, required=variant is not None,
                        default=ROOT / "crossearth/configs/potsdam_irrg_to_vaihingen.json")
    parser.add_argument("--pred-dir", type=Path, help="Save PNG masks in the same ID convention as the labels")
    parser.add_argument("--output", type=Path, help="Save metrics as JSON")
    args = parser.parse_args()
    validate_backbone(parser, args)
    config_path = args.config
    # Commands from the first release used the optical project's path for SAR configs.
    if (variant is None and args.variant == "crossearth_sar" and not config_path.exists()
            and config_path.resolve().parent == ROOT / "crossearth/configs"):
        config_path = ROOT / "crossearth-sar/configs" / config_path.name
    jt.flags.use_cuda = 1
    jt.flags.amp_level = 0
    jt.flags.use_tensorcore = 0
    metrics = evaluate(args.checkpoint, args.data_root, json.loads(config_path.read_text()), args.pred_dir,
                       variant=args.variant, backbone=args.backbone, task_weights=args.task_weights)
    result = json.dumps(metrics, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(result + "\n")
    print(result)
