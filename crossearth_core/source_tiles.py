"""Source tile augmentation and reproducible batches for optical and SAR segmentation."""
import cv2
import numpy as np
from PIL import Image

from .tiles import label_ids, normalize_rgb, validation_tiles


def distort(bgr, rng):
    def convert(image, gain=1., offset=0.):
        return np.clip(image.astype(np.float32) * gain + offset, 0, 255).astype(np.uint8)

    def contrast(image):
        if rng.integers(2):
            return convert(image, gain=rng.uniform(0.5, 1.5))
        return image

    if rng.integers(2):
        bgr = convert(bgr, offset=rng.uniform(-32, 32))
    early_contrast = rng.integers(2)
    if early_contrast:
        bgr = contrast(bgr)
    if rng.integers(2):
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        hsv[:, :, 1] = convert(hsv[:, :, 1], gain=rng.uniform(0.5, 1.5))
        bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    if rng.integers(2):
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        hsv[:, :, 0] = (hsv[:, :, 0].astype(np.int32) + rng.integers(-18, 18)) % 180
        bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    return bgr if early_contrast else contrast(bgr)


def training_tile(image, mask, config, rng):
    side = config["tile_size"]
    aug = config["train"]["augmentation"]
    bgr = cv2.imread(str(image), cv2.IMREAD_COLOR)
    with Image.open(mask) as handle:
        raw = np.asarray(handle)
    if bgr is None or bgr.shape[:2] != (side, side) or raw.shape != (side, side) or raw.dtype != np.uint8:
        raise ValueError(f"Expected matching {side}px RGB and uint8 label tiles: {image}, {mask}")
    gt = label_ids(raw, config)
    if "resize_scales" in aug:
        scaled = int(rng.choice(aug["resize_scales"]))
    else:
        scaled = max(1, int(side * rng.uniform(*aug["resize_ratio"])))
    bgr = cv2.resize(bgr, (scaled, scaled), interpolation=cv2.INTER_LINEAR)
    gt = cv2.resize(gt, (scaled, scaled), interpolation=cv2.INTER_NEAREST)

    def crop_origin():
        return rng.integers(0, max(scaled - side, 0) + 1, size=2)

    y, x = crop_origin()
    if aug["cat_max_ratio"] < 1:
        for _ in range(10):
            ids, counts = np.unique(gt[y:y + side, x:x + side], return_counts=True)
            counts = counts[ids != 255]
            if len(counts) > 1 and counts.max() < aug["cat_max_ratio"] * counts.sum():
                break
            y, x = crop_origin()
    bgr, gt = bgr[y:y + side, x:x + side], gt[y:y + side, x:x + side]
    if rng.random() < aug["flip_prob"]:
        bgr, gt = bgr[:, ::-1], gt[:, ::-1]
    if aug["photometric"]:
        bgr = distort(bgr, rng)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    normalized = normalize_rgb(rgb, config["mean"], config["std"])[0]
    h, w = gt.shape
    image_out = np.zeros((3, side, side), np.float32)
    label_out = np.full((side, side), 255, np.uint8)
    image_out[:, :h, :w], label_out[:h, :w] = normalized, gt
    return image_out, label_out


class TileBatches:
    """Infinite, shuffled epochs. The logical step determines samples and augmentation on resume."""
    def __init__(self, root, config):
        self.config = config
        self.pairs = list(validation_tiles(root, config["train"]))
        if not self.pairs:
            raise ValueError("Empty source training split")
        self.seed = config["train"]["seed"]
        self.epoch = None

    def batch(self, step, batch_size):
        images, labels = [], []
        for index in range(step * batch_size, (step + 1) * batch_size):
            epoch, position = divmod(index, len(self.pairs))
            if epoch != self.epoch:
                self.order = np.random.default_rng([self.seed, epoch, 0]).permutation(len(self.pairs))
                self.epoch = epoch
            pair = self.pairs[self.order[position]]
            rng = np.random.default_rng([self.seed, index, 1])
            image, label = training_tile(*pair, self.config, rng)
            images.append(image)
            labels.append(label)
        return np.stack(images), labels
