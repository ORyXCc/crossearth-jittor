"""Evaluate an Earth-Adapter configuration on its complete target split."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="Path to a task JSON under configs/")
    parser.add_argument("--checkpoint-dir", type=Path, default=ROOT / "checkpoints")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    args = parser.parse_args()
    import jittor as jt
    from earth_adapter.datasets.tiles import load_tile, validation_tiles
    from earth_adapter.models.segmentors.earth_adapter import EarthSegmenter

    cfg = json.loads(args.config.read_text())
    classes = cfg["classes"]
    n = len(classes)
    pairs = list(validation_tiles(args.data_root, cfg))
    hist = np.zeros((n, n), dtype=np.int64)
    jt.flags.use_cuda = 1
    jt.flags.amp_level = 0
    jt.flags.use_tensorcore = 0
    with jt.no_grad():
        model = EarthSegmenter(cfg, args.checkpoint_dir).eval()
        for i, (image, mask) in enumerate(pairs, 1):
            x, gt = load_tile(image, mask, cfg)
            scores = model(jt.array(x)).numpy()
            if scores.shape != (1, n, 512, 512) or not np.isfinite(scores).all():
                raise ValueError(f"Invalid scores for {image}")
            pred = scores[0].argmax(0)
            valid = gt != 255
            ids = gt[valid].astype(np.int64) * n + pred[valid]
            hist += np.bincount(ids, minlength=n*n).reshape(n, n)
            if i % 100 == 0:
                print(f"{i}/{len(pairs)}", flush=True)
    iou = 100 * hist.diagonal() / (hist.sum(0) + hist.sum(1) - hist.diagonal())
    print(json.dumps(dict(task=cfg["task"], images=len(pairs), mIoU=float(iou.mean()),
                          class_IoU=dict(zip(classes, iou.tolist()))), indent=2))


if __name__ == "__main__":
    main()
