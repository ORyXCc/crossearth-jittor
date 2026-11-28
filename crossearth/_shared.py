"""Import the shared Jittor modules shipped in the sibling Earth-Adapter tree."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "earth-adapter"))
try:
    from earth_adapter.datasets.tiles import load_tile, validation_tiles, normalize_rgb
    from earth_adapter.models.backbones.moa_dino import EarthPatch16
    from earth_adapter.models.backbones.dino_layers import NestedVarBlock, Mlp
    from earth_adapter.models.backbones.earth_adapter import low_frequency_mask, split_frequencies
    from earth_adapter.models.decode_heads.mask2former import Mask2FormerHead
    from earth_adapter.weights import check_state, check_tensors
finally:
    sys.path.pop(0)
