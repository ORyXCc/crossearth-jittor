"""Checkpointing and metrics shared by the two independent Jittor training entry points."""
from pathlib import Path

import jittor as jt
import numpy as np

from .experiment import atomic_path, file_hash, write_json
from .evaluate import evaluate_model
from .weights import check_tensors


def save(path, obj):
    with atomic_path(path) as temp:
        jt.save(obj, str(temp))


def load_weights(params, state):
    check_tensors(params, state)
    for name, variable in params.items():
        variable.assign(jt.array(state[name]))


class TrainingState:
    def __init__(self, exp, model, params):
        self.exp = exp
        self.model = model
        self.params = params
        self.best = -1.0
        self.weights_id = dict(task=exp.cfg["task"], classes=exp.cfg["classes"],
                               backbone_sha256=file_hash(exp.backbone))

    def test(self, path, output):
        ckpt = jt.load(str(path))
        if ckpt["weights_id"] != self.weights_id:
            raise ValueError("Checkpoint classes, task or frozen backbone differ")
        load_weights(self.params, ckpt["weights"])
        result = dict(step=ckpt["step"], **evaluate_model(self.model, self.exp.pairs, self.exp.val_cfg))
        write_json(output or self.exp.work / "test.json", result)
        print(f"step {result['step']}  images {result['images']}  mIoU {result['mIoU']:.6f}", flush=True)
        return result

    def start(self, args, init=None):
        exp = self.exp
        recent = exp.work / "latest.pkl"
        self.recipe = dict(config=exp.cfg, train_root=str(exp.train_root), val_root=str(exp.val_root),
                           val_images=len(exp.pairs), **self.weights_id, task_init_sha256=file_hash(init) if init else None)
        opts = exp.train["optimizer"]
        groups = [dict(params=[], names=[], weight_decay=wd) for wd in (opts["weight_decay"], 0.)]
        for name, p in self.params.items():
            p.start_grad()
            no_decay = any(k in name for k in ("norm", ".gn.", "query_embed", "level_embed", "learnable_tokens", "reins.scale"))
            group = groups[int(no_decay)]
            group["names"].append(name)
            group["params"].append(p)
        self.opt = jt.optim.AdamW(groups, **opts)
        step = 0
        if args.resume:
            ckpt = jt.load(str(recent))
            if ckpt["recipe"] != self.recipe:
                raise ValueError("The checkpoint and the requested training recipe differ")
            load_weights(self.params, ckpt["weights"])
            if len(ckpt["adam"]) != len(groups):
                raise ValueError("AdamW group count differs")
            for group, saved in zip(self.opt.param_groups, ckpt["adam"]):
                if group["names"] != saved["names"]:
                    raise ValueError("AdamW parameter order differs")
                for field in ("m", "values"):
                    if len(group[field]) != len(saved[field]):
                        raise ValueError("Incomplete AdamW state")
                    for param, value in zip(group[field], saved[field]):
                        if tuple(param.shape) != tuple(value.shape):
                            raise ValueError("AdamW moment shape differs")
                        param.assign(jt.array(value))
            step, self.best = ckpt["step"], ckpt["best"]
            self.opt.n_step = step
            if step >= exp.stop:
                raise ValueError("stop-after must exceed the saved step")
            exp.trim_history(step)
        elif recent.exists() or (exp.work / "metrics.jsonl").exists():
            raise FileExistsError("Use a fresh work directory or --resume")
        write_json(exp.work / "recipe.json", self.recipe)
        exp.record("resume" if args.resume else "start", step, train_tiles=exp.train["tiles"], val_tiles=len(exp.pairs),
                   batch_size=exp.train["batch_size"], trainable=sum(p.numel() for p in self.params.values()))
        return step

    def finish_update(self, step, parts, lr):
        exp = self.exp
        values = parts.numpy()
        if not np.isfinite(values).all():
            raise FloatingPointError(f"Non-finite segmentation loss at {step}")
        self.opt.lr = lr
        self.opt.step(parts.sum())
        jt.sync_all(True)
        exp.record("train", step, loss=float(values.sum(dtype=np.float64)), lr=lr)
        validate = step % exp.train["val_interval"] == 0 or step == exp.stop
        checkpoint = step % exp.train["checkpoint_interval"] == 0 or step == exp.stop
        if not (validate or checkpoint):
            return
        weights = {k: p.numpy() for k, p in self.params.items()}
        inference = dict(weights=weights, weights_id=self.weights_id, step=step)
        if validate:
            metrics = evaluate_model(self.model, exp.pairs, exp.val_cfg)
            exp.record("val", step, **metrics)
            if metrics["mIoU"] > self.best:
                self.best = metrics["mIoU"]
                save(exp.work / "best.pkl", inference)
        if checkpoint:
            adam = [{k: ([v.numpy() for v in g[k]] if k != "names" else g[k])
                     for k in ("names", "m", "values")} for g in self.opt.param_groups]
            save(exp.work / "latest.pkl", dict(**inference, recipe=self.recipe, best=self.best, adam=adam))
            if step == exp.stop:
                save(exp.work / "final.pkl", inference)
            exp.record("checkpoint", step, best_mIoU=self.best)
