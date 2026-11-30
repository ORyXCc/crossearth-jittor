"""Command-line options for loading released checkpoints from the source tree."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def add_model_arguments(parser, variant):
    if variant is None:
        parser.add_argument("--variant", choices=("crossearth", "crossearth_sar", "crossearth_gate"),
                            default="crossearth")
    else:
        parser.set_defaults(variant=variant)
    parser.set_defaults(task_weights=None)
    if variant == "earth_adapter":
        parser.add_argument("--task-weights", type=Path, help="Use an exported training task checkpoint")
        parser.add_argument("--checkpoint-dir", dest="checkpoint", type=Path,
                            default=ROOT / "earth-adapter" / "checkpoints",
                            help="Directory with the task weights and dinov2_earth_patch16.pth")
    else:
        parser.add_argument("--checkpoint", required=True, type=Path)
    if variant in (None, "crossearth_gate"):
        parser.add_argument("--backbone", type=Path, required=variant == "crossearth_gate",
                            help="Shared Jittor earth_patch16 weights for Gate")
    else:
        parser.set_defaults(backbone=None)


def validate_backbone(parser, args):
    if (args.variant == "crossearth_gate") != (args.backbone is not None):
        parser.error("Supply --backbone when using CrossEarth-Gate")
