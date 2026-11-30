"""Fisher component selection and AdamW for intermittently active Gate parameters."""
from collections import defaultdict
import math

import jittor as jt
import numpy as np


def component(name):
    if name.startswith("decode_head."):
        return None
    layer = int(name.split(".")[2])
    if ".lora_" in name or name.endswith(".attn.qkv.bias"):
        return layer, 0
    if ".adapter1." in name:
        return layer, 1
    if ".adapter2" in name or ".adapter3" in name:
        return layer, 2
    raise ValueError(f"Unknown Gate parameter {name}")


class GateAdamW(jt.optim.Optimizer):
    def __init__(self, model, cfg):
        self.cfg = cfg
        groups = {}
        for name, p in model.task_variables().items():
            key = component(name)
            decay = 0. if any(k in name for k in ("norm", ".gn.", "query_embed", "level_embed")) else cfg["weight_decay"]
            group = groups.setdefault((key, decay), dict(key=key, decay=decay, names=[], params=[], step=0))
            group["names"].append(name)
            group["params"].append(p)
        super().__init__(list(groups.values()), lr=cfg["lr"])
        self.components = {key for key, _ in groups if key is not None}
        self.counts = np.zeros((len(model.backbone.blocks), 3), np.int64)
        for g in self.param_groups:
            g["m"] = [jt.zeros_like(p).stop_grad() for p in g["params"]]
            g["v"] = [jt.zeros_like(p).stop_grad() for p in g["params"]]
            if g["key"] is not None:
                self.counts[g["key"]] += sum(p.numel() for p in g["params"])
        if not np.all(self.counts):
            raise ValueError("Each ViT layer must have three nonempty PEFT components")

    def activate(self, winners):
        for g in self.param_groups:
            active = g["key"] is None or g["key"] in winners
            for p in g["params"]:
                if active:
                    p.start_grad()
                else:
                    p.stop_grad()

    def step(self, lr):
        # Torch increments Adam's bias-correction clock only when this group has gradients.
        b1, b2 = self.cfg["betas"]
        self.pre_step(None)
        for g in self.param_groups:
            if g["params"][0].is_stop_grad():
                continue
            g["step"] += 1
            step_size = lr / (1 - b1 ** g["step"])
            correction = math.sqrt(1 - b2 ** g["step"])
            for p, grad, m, v in zip(g["params"], g["grads"], g["m"], g["v"]):
                m.update(b1 * m + (1 - b1) * grad)
                v.update(b2 * v + (1 - b2) * grad * grad)
                denom = v.sqrt() / correction + self.cfg["eps"]
                p.update(p * (1 - lr * g["decay"]) - step_size * m / denom)
        self.post_step()

    def squared_gradients(self):
        totals = defaultdict(list)
        for g in self.param_groups:
            if g["key"] is not None:
                totals[g["key"]].extend((grad * grad).sum() for grad in g["grads"])
        scores = jt.concat([sum(totals[k]) for k in sorted(self.components)]).numpy()
        if not np.isfinite(scores).all():
            raise FloatingPointError("Non-finite Fisher gradient")
        return scores.reshape(self.counts.shape)

    def save_slots(self):
        return [dict(names=g["names"], step=g["step"], m=[v.numpy() for v in g["m"]],
                     v=[v.numpy() for v in g["v"]]) for g in self.param_groups]

    def load_slots(self, slots):
        if len(slots) != len(self.param_groups):
            raise ValueError("Different AdamW group count")
        for g, src in zip(self.param_groups, slots):
            if g["names"] != src["names"]:
                raise ValueError("Different AdamW parameter ordering")
            g["step"] = src["step"]
            for field in ("m", "v"):
                if len(src[field]) != len(g[field]):
                    raise ValueError("Incomplete AdamW slots")
                for slot, value in zip(g[field], src[field]):
                    if tuple(slot.shape) != value.shape:
                        raise ValueError("AdamW moment shape mismatch")
                    slot.assign(jt.array(value))


def rank_components(sum_squares, counts, samples, top):
    # The upstream extra division by num_samples is common to every score.
    mean = sum_squares / (counts * samples)
    totals = mean.sum(axis=0)
    fractions = np.divide(mean, totals, out=np.zeros_like(mean), where=totals > 0)
    # Rank within each family across layers, then take at most one winner per layer.
    best_type = fractions.argmax(axis=1)
    scores = fractions[np.arange(len(best_type)), best_type]
    layers = np.argsort(-scores, kind="stable")[:top]
    return {(int(layer), int(best_type[layer])) for layer in layers}
