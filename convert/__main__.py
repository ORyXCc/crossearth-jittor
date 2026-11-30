import argparse
import os
import sys

from . import convert_crossearth, convert_dinov2


def main():
    parser = argparse.ArgumentParser(description="Convert CrossEarth or DINOv2 checkpoints for Jittor")
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", required=True)
    variants = ("crossearth", "crossearth_sar", "crossearth_gate")
    parser.add_argument("--variant", choices=(*variants, "earth_patch16", "official_vitl14"), required=True)
    parser.add_argument("--torch-python", default=sys.executable)
    parser.add_argument("--backbone", help="Matching DINOv2 backbone for a partial CrossEarth or Gate checkpoint")
    parser.add_argument("--cutoff-ratio", type=float, help="Gate frequency cutoff for a custom task filename")
    args = parser.parse_args()
    if args.cutoff_ratio is not None and args.variant != "crossearth_gate":
        parser.error("--cutoff-ratio requires --variant crossearth_gate")
    if args.variant == "crossearth_gate" and args.backbone is None:
        parser.error("crossearth_gate requires --backbone with the converted earth_patch16 weights")
    if args.backbone and args.variant not in ("crossearth", "crossearth_gate"):
        parser.error("--backbone is only used with crossearth or crossearth_gate")
    # The converter validates weights on CPU, even with a CUDA build of PyTorch.
    os.environ.setdefault("nvcc_path", "")
    os.environ.setdefault("use_mkl", "0")
    if args.variant in variants:
        output = convert_crossearth(args.source, args.output, args.torch_python, args.backbone,
                                    variant=args.variant, cutoff_ratio=args.cutoff_ratio)
    else:
        output = convert_dinov2(args.source, args.output, args.variant, args.torch_python)
    print(output)


if __name__ == "__main__":
    main()
