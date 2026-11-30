import numpy as np
from PIL import Image


def validation_tiles(root, config):
    images, masks = root / config["images"], root / config["masks"]
    suffix = config.get("suffix", ".png")
    pairs = [(path, masks / path.relative_to(images)) for path in sorted(images.rglob("*" + suffix))]
    if len(pairs) != config["tiles"]:
        raise ValueError(f"Expected {config['tiles']} {suffix} tiles in {images}, found {len(pairs)}")
    for image, mask in pairs:
        if not mask.is_file():
            raise FileNotFoundError(mask)
        yield image, mask


def normalize_rgb(rgb, mean, std):
    mean = np.asarray(mean, dtype=np.float32)
    std = np.asarray(std, dtype=np.float32)
    return np.ascontiguousarray(((rgb - mean) / std).transpose(2, 0, 1)[None])


def label_ids(raw, config):
    if config.get("reduce_zero_label", True):
        raw = np.where((raw == 0) | (raw == 255), 255, raw - np.uint8(1)).astype(np.uint8)
    if np.any((raw >= len(config["classes"])) & (raw != 255)):
        raise ValueError("Mask contains an unknown class ID")
    return raw


def load_tile(image, mask, config):
    with Image.open(image) as f:
        rgb = np.asarray(f.convert("RGB"), dtype=np.float32)
    with Image.open(mask) as f:
        raw = np.asarray(f)
    size = config.get("tile_size", 512)
    if rgb.shape != (size, size, 3) or raw.shape != (size, size) or raw.dtype != np.uint8:
        raise ValueError(f"Expected a {size}x{size} image and single-channel label: {image}, {mask}")
    x = normalize_rgb(rgb, config["mean"], config["std"])
    return x, label_ids(raw, config)
