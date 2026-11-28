"""Evaluate an Earth-Adapter configuration on its complete target split."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="Path to a task JSON under configs/")
    parser.add_argument("--checkpoint-dir", type=Path, default=ROOT / "checkpoints")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    args = parser.parse_args()
    import jittor as jt
    from crossearth_core.evaluate import evaluate

    cfg = json.loads(args.config.read_text())
    jt.flags.use_cuda = 1
    jt.flags.amp_level = 0
    jt.flags.use_tensorcore = 0
    metrics = evaluate(args.checkpoint_dir, args.data_root, cfg, variant="earth_adapter")
    # The original command reported NaN when a class was absent from the split.
    iou = {name: value if value is not None else float("nan")
           for name, value in metrics["class_IoU"].items()}
    mean_iou = metrics["mIoU"] if None not in metrics["class_IoU"].values() else float("nan")
    print(json.dumps(dict(task=cfg["task"], images=metrics["images"], mIoU=mean_iou,
                          class_IoU=iou), indent=2))


if __name__ == "__main__":
    main()
