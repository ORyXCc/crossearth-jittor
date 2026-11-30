"""Load a released Jittor model from its project."""
from importlib import import_module


def load_model(variant, checkpoint, backbone=None, *, config=None, task_weights=None):
    """Load a task checkpoint, or Earth-Adapter's checkpoint directory and task config."""
    if variant == "crossearth_gate":
        if backbone is None:
            raise ValueError("CrossEarth-Gate requires the shared earth_patch16 backbone")
        model = import_module("crossearth-gate.model").CrossEarthGate
        return model.from_checkpoint(checkpoint, backbone)
    if backbone is not None:
        raise ValueError("Only Gate accepts a separate backbone path")
    if variant == "crossearth_sar":
        model = import_module("crossearth-sar.model").CrossEarthSAR
        return model.from_checkpoint(checkpoint)
    if variant == "earth_adapter":
        if config is None:
            raise ValueError("Earth-Adapter requires a task config")
        model = import_module("earth-adapter.model").EarthSegmenter
        return model(config, checkpoint, task_weights=task_weights).eval()
    if variant == "crossearth":
        from crossearth.model import CrossEarth
        return CrossEarth.from_checkpoint(checkpoint)
    raise ValueError(f"Unknown segmentation variant: {variant}")
