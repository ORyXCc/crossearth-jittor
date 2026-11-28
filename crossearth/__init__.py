"""CrossEarth semantic segmentation in Jittor."""


def load_model(variant, checkpoint, backbone=None):
    if variant == "crossearth_gate":
        from .gate import CrossEarthGate
        if backbone is None:
            raise ValueError("CrossEarth-Gate requires the shared earth_patch16 backbone")
        return CrossEarthGate.from_checkpoint(checkpoint, backbone)
    if backbone is not None:
        raise ValueError("Only Gate uses a separate backbone at inference time")
    if variant == "crossearth_sar":
        from .sar import CrossEarthSAR
        return CrossEarthSAR.from_checkpoint(checkpoint)
    if variant == "crossearth":
        from .model import CrossEarth
        return CrossEarth.from_checkpoint(checkpoint)
    raise ValueError(f"Unknown segmentation variant: {variant}")
