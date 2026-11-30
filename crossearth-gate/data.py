"""Paired source–target sampling and DACS class mixing for the optical Gate task."""
import numpy as np
from crossearth_core.source_tiles import training_tile
from crossearth_core.tiles import validation_tiles


class DomainPairs:
    def __init__(self, root, cfg):
        self.cfg = cfg
        self.source = list(validation_tiles(root, cfg["train"]))
        self.target = list(validation_tiles(root, cfg["target"]))
        self.length = max(len(self.source), len(self.target))
        self.epoch = None

    def batch(self, step):
        c = self.cfg["train"]
        source, labels, target = [], [], []
        for pos in range(step * c["batch_size"], (step + 1) * c["batch_size"]):
            epoch, offset = divmod(pos, self.length)
            if epoch != self.epoch:
                self.order = np.random.default_rng([c["seed"], epoch, 0]).permutation(self.length)
                self.epoch = epoch
            idx = self.order[offset]
            rng = np.random.default_rng([c["seed"], pos, 1])
            image, gt = training_tile(*self.source[idx % len(self.source)], self.cfg, rng)
            source.append(image)
            labels.append(gt)
            # The original target pipeline uses its label for class-aware random cropping only.
            image, _ = training_tile(*self.target[idx % len(self.target)], self.cfg, rng)
            target.append(image)
        return np.stack(source), np.stack(labels), np.stack(target)


def mix_domains(source, labels, target, pseudo, rng):
    masks = []
    for gt in labels:
        classes = np.unique(gt)
        chosen = rng.choice(classes, (len(classes) + 1) // 2, replace=False)
        masks.append(np.isin(gt, chosen))
    masks = np.stack(masks)
    return np.where(masks[:, None], source, target), np.where(masks, labels, pseudo)
