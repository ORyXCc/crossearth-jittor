"""Data and experiment bookkeeping for the CrossEarth optical and SAR reference recipes."""
import argparse
import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import tempfile

from .source_tiles import TileBatches
from .tiles import validation_tiles

ROOT = Path(__file__).resolve().parents[1]


def parser(description, default_config):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--config", type=Path, default=default_config)
    p.add_argument("--data-root", type=Path, default=ROOT / "data")
    p.add_argument("--train-root", type=Path, help="Override train.root for this machine")
    p.add_argument("--val-root", type=Path, help="Override val.root for this machine")
    p.add_argument("--backbone", type=Path, help="Override the pretrained weights in the config")
    p.add_argument("--work-dir", type=Path, required=True)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--stop-after", type=int, help="End this invocation at an absolute update")
    p.add_argument("--val-limit", type=int, help="Evaluate the first N sorted pairs for a smoke test")
    p.add_argument("--test", type=Path, metavar="CHECKPOINT", help="Evaluate a saved checkpoint")
    p.add_argument("--output", type=Path, help="JSON output for a standalone test")
    return p


class Experiment:
    def __init__(self, args, task):
        self.cfg = json.loads(args.config.read_text())
        self.train = self.cfg["train"]
        val = self.cfg["val"]
        if self.cfg["task"] != task:
            raise ValueError(f"Expected the {task} config")
        self.work = args.work_dir.resolve()
        self.train_root = (args.train_root or args.data_root / self.train["root"]).resolve()
        self.val_root = (args.val_root or args.data_root / val["root"]).resolve()
        self.backbone = (args.backbone or ROOT / self.cfg["backbone"]).resolve()
        self.val_cfg = {**self.cfg, **val}
        self.pairs = list(validation_tiles(self.val_root, val))
        if args.val_limit is not None:
            if not 1 <= args.val_limit <= len(self.pairs):
                raise ValueError("val-limit must be within the target split")
            self.pairs = self.pairs[:args.val_limit]
        self.stop = self.train["max_iters"] if args.stop_after is None else args.stop_after
        if not 1 <= self.stop <= self.train["max_iters"] <= self.train["poly_end"]:
            raise ValueError("Expected 1 <= stop-after <= max_iters <= poly_end")
        if min(self.train[k] for k in ("batch_size", "checkpoint_interval", "log_interval", "val_interval")) < 1:
            raise ValueError("Batch size and intervals must be positive")
        if args.test and (args.resume or args.stop_after):
            raise ValueError("Use --test independently of training flags")
        self.work.mkdir(parents=True, exist_ok=True)

    def source(self):
        return TileBatches(self.train_root, self.cfg)

    def recipe(self, init=None):
        return dict(config=self.cfg, train_root=str(self.train_root), val_root=str(self.val_root),
                    val_images=len(self.pairs), backbone_sha256=file_hash(self.backbone),
                    task_init_sha256=file_hash(init) if init else None)

    def lr(self, completed):
        steps = self.train["poly_end"] - 1
        return self.train["optimizer"]["lr"] * (1 - completed / max(1, steps))**self.train["poly_power"]

    def record(self, event, step, **values):
        line = json.dumps(dict(event=event, step=step, **values), allow_nan=False)
        with (self.work / "metrics.jsonl").open("a") as f:
            f.write(line + "\n")
        if event != "train" or step == 1 or step % self.train["log_interval"] == 0 or step == self.stop:
            print(line, flush=True)

    def trim_history(self, step):
        path = self.work / "metrics.jsonl"
        if not path.exists():
            return
        with path.open() as src, atomic_path(path) as tmp, tmp.open("w") as out:
            for line in src:
                if line.endswith("\n") and json.loads(line)["step"] <= step:
                    out.write(line)

    @contextlib.contextmanager
    def lock(self):
        with (self.work / ".train.lock").open("a") as f:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            yield


@contextlib.contextmanager
def atomic_path(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=path.suffix, delete=False) as f:
        temp = Path(f.name)
    try:
        yield temp
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def write_json(path, obj):
    with atomic_path(path) as temp:
        temp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()
