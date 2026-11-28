"""Convert an original DINOv2-L backbone into a plain tensor .pth for Jittor."""
from pathlib import Path
import subprocess
import sys
import tempfile


def convert_dinov2(source, output, variant, torch_python=sys.executable):
    """Return the verified Jittor-readable .pth; source and output must differ."""
    if variant not in ("earth_patch16", "official_vitl14"):
        raise ValueError(f"Unknown DINOv2 variant: {variant}")
    source, output = Path(source).resolve(strict=True), Path(output).resolve()
    if output == source or output.suffix != ".pth":
        raise ValueError("Choose a separate .pth output file")
    import jittor as jt
    here = Path(__file__).resolve().parent
    sys.path.insert(0, str(here.parent / "earth-adapter"))
    try:
        from earth_adapter.models.backbones.moa_dino import EarthPatch16
        from earth_adapter.models.backbones.dino_v2 import DINOv2
        from earth_adapter.weights import check_state
    finally:
        sys.path.pop(0)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp, jt.flag_scope(use_cuda=0):
        converted = Path(tmp) / output.name
        subprocess.run([str(torch_python), str(here / "_export.py"), str(source), str(converted)], check=True)
        target = EarthPatch16() if variant == "earth_patch16" else DINOv2("vitl")
        check_state(target, jt.load(str(converted)))
        converted.replace(output)
    return output
