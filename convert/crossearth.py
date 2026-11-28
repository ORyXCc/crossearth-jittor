"""Convert a full MMSeg checkpoint (or a task checkpoint plus its backbone)."""
from pathlib import Path
import subprocess
import sys
import tempfile


def convert_crossearth(source, output, torch_python=sys.executable, backbone=None, *,
                       variant="crossearth", cutoff_ratio=None):
    """Export inference weights and validate them against the selected Jittor model."""
    import jittor as jt
    from crossearth import load_model

    if variant not in ("crossearth", "crossearth_sar", "crossearth_gate"):
        raise ValueError(f"Unknown segmentation variant: {variant}")
    if variant == "crossearth_sar" and backbone is not None:
        raise ValueError("CrossEarth-SAR task checkpoints already contain their backbone")
    if variant == "crossearth_gate" and backbone is None:
        raise ValueError("CrossEarth-Gate requires --backbone with the converted earth_patch16 weights")
    if cutoff_ratio is not None and variant != "crossearth_gate":
        raise ValueError("--cutoff-ratio is only used with CrossEarth-Gate")

    source = Path(source).resolve(strict=True)
    output = Path(output).resolve()
    backbone = Path(backbone).resolve(strict=True) if backbone is not None else None
    if output.suffix != ".pth" or output in (source, backbone):
        raise ValueError("Choose a separate .pth output file")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as directory:
        candidate = Path(directory) / output.name
        command = [str(torch_python), str(Path(__file__).with_name("_export_crossearth.py")),
                   str(source), str(candidate)]
        if variant == "crossearth" and backbone is not None:
            command.append(str(backbone))
        command.extend(("--variant", variant))
        if cutoff_ratio is not None:
            command.extend(("--cutoff-ratio", str(cutoff_ratio)))
        subprocess.run(command, check=True)
        with jt.flag_scope(use_cuda=0), jt.no_grad():
            model = load_model(variant, candidate, backbone if variant == "crossearth_gate" else None)
            print(f"Validated {len(model.state_dict())} parameters, "
                  f"{model.tile_size}px, {model.num_classes} classes", flush=True)
        candidate.replace(output)
    return output
