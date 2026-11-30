"""Single-GPU Earth-Adapter DG training from the pre-trained DINOv2-L/16 backbone."""
import argparse
from collections import deque
import fcntl
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

import numpy as np

ROOT = Path(__file__).resolve().parent


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/DG/dinov2/earth_adapter/pr2vi.json")
    parser.add_argument("--data-root", type=Path, default=ROOT.parent / "data" / "Geo_dataset")
    parser.add_argument("--checkpoint-dir", type=Path, default=ROOT / "checkpoints",
                        help="Directory containing dinov2_earth_patch16.pth")
    parser.add_argument("--work-dir", required=True, type=Path)
    parser.add_argument("--resume", action="store_true", help="Restore latest.pkl in this work directory")
    parser.add_argument("--stop-after", type=int, help="Stop at this absolute update, keeping the full LR schedule")
    parser.add_argument("--val-limit", type=int, help="Validate on the first N sorted tiles (smoke testing)")
    parser.add_argument("--batch-size", type=int, help="Effective number of images per optimizer update")
    parser.add_argument("--micro-batch-size", type=int, help="Images per GPU forward/backward pass")
    return parser.parse_args()


def optimizer_for(model, config):
    import jittor as jt
    # Torch leaves inactive frequency branches without a grad. AdamW must skip their decay too.
    groups = {True: {"params": [], "names": [], "weight_decay": 0.},
              False: {"params": [], "names": [], "weight_decay": config["weight_decay"]}}
    for prefix, module in model.task_modules():
        for name, p in module.named_parameters():
            parts = name.split(".")
            if module is model.adapter and parts[0] in ("router", "mlp_list2", "mlp_list3"):
                if int(parts[1]) not in model.adapter.fft_layer:
                    p.stop_grad()
                    continue
            no_decay = any(k in name for k in ("norm", ".gn.", "query_embed", "level_embed"))
            groups[no_decay]["params"].append(p)
            groups[no_decay]["names"].append(prefix + name)
    return jt.optim.AdamW(list(groups.values()), **config)


def atomically_save(obj, path):
    import jittor as jt
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".", suffix=path.suffix, delete=False) as f:
        temporary = Path(f.name)
    try:
        jt.save(obj, str(temporary))
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def save_checkpoint(path, weights, opt, iteration, best, recipe):
    # Persist Adam moments and their exact parameter order. Gradients are empty between updates.
    groups = [{"names": g["names"], "m": [v.numpy() for v in g["m"]],
               "v": [v.numpy() for v in g["values"]]} for g in opt.param_groups]
    atomically_save(dict(version=1, step=iteration, best_miou=best, recipe=recipe,
                         weights=weights, adam=groups), path)


def restore(path, model, opt, recipe):
    import jittor as jt
    state = jt.load(str(path))
    if state["version"] != 1 or state["recipe"] != recipe:
        raise ValueError("Resume requires the same backbone, data/loss recipe, batch size and validation scope")
    model.load_task_state(state["weights"])
    if len(state["adam"]) != len(opt.param_groups):
        raise ValueError("AdamW group count differs")
    for group, saved in zip(opt.param_groups, state["adam"]):
        if group["names"] != saved["names"]:
            raise ValueError("AdamW parameter names/order differ")
        for field, key in (("m", "m"), ("values", "v")):
            if len(group[field]) != len(saved[key]):
                raise ValueError("Incomplete AdamW moments")
            for slot, array in zip(group[field], saved[key]):
                if tuple(slot.shape) != array.shape:
                    raise ValueError("AdamW moment shape differs")
                slot.assign(jt.array(array))
    opt.n_step = state["step"]
    return state["step"], state["best_miou"]


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def check_config(cfg, args):
    c = cfg["train"]
    for option in ("batch_size", "micro_batch_size"):
        override = getattr(args, option)
        if override is not None:
            c[option] = override
    for key in ("batch_size", "micro_batch_size", "max_iters", "val_interval", "checkpoint_interval", "log_interval"):
        if not isinstance(c[key], int) or c[key] < 1:
            raise ValueError(f"train.{key} must be a positive integer")
    stop = c["max_iters"] if args.stop_after is None else args.stop_after
    if not 1 <= stop <= c["max_iters"] or (args.val_limit is not None and args.val_limit < 1):
        raise ValueError("Check --stop-after against max_iters and use a positive --val-limit")
    loss = c["loss"]
    if (loss["num_points"] < 1 or loss["oversample_ratio"] < 1 or
            not 0 <= loss["importance_sample_ratio"] <= 1 or loss["no_object_weight"] <= 0):
        raise ValueError("Invalid point sampling or no-object weight")
    if cfg["tile_size"] != 512 or len(cfg["classes"]) != 6:
        raise ValueError("This DG recipe expects 512px tiles and six ISPRS classes")
    return stop


def run(args):
    import jittor as jt
    from crossearth_core.source_tiles import TileBatches
    from crossearth_core.tiles import validation_tiles
    from crossearth_core.evaluate import evaluate_model
    from crossearth_core.decode_heads.criterion import normalizers, segmentation_losses, semantic_targets
    from .model import EarthSegmenter

    cfg = json.loads(args.config.read_text())
    stop = check_config(cfg, args)
    c, work = cfg["train"], args.work_dir
    latest = work / "latest.pkl"
    if not args.resume and latest.exists():
        raise FileExistsError(f"{latest} exists; pass --resume or use a new work directory")
    source = TileBatches(args.data_root, cfg)
    pairs = list(validation_tiles(args.data_root, cfg))[:args.val_limit]
    backbone = args.checkpoint_dir / "dinov2_earth_patch16.pth"
    recipe = dict(config=cfg, val_images=len(pairs), backbone_sha256=file_sha256(backbone))
    jt.flags.use_cuda = 1
    jt.flags.amp_level = 0
    jt.flags.use_tensorcore = 0
    jt.set_global_seed(c["seed"])
    model = EarthSegmenter(cfg, args.checkpoint_dir, load_task=False)
    model.train()
    model.backbone.eval()
    opt = optimizer_for(model, c["optimizer"])
    start, best = restore(latest, model, opt, recipe) if args.resume else (0, -1.)
    if stop <= start:
        raise ValueError(f"Checkpoint is already at {start}; stop-after must be greater")
    events = work / "metrics.jsonl"

    def record(event, **fields):
        line = json.dumps(dict(event=event, **fields), ensure_ascii=False, allow_nan=False)
        print(line, flush=True)
        with events.open("a", encoding="utf-8") as out:
            out.write(line + "\n")

    (work / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    frozen_count = sum(p.numel() for p in model.backbone.parameters() if p.is_stop_grad())
    trainable_count = sum(p.numel() for g in opt.param_groups for p in g["params"])
    record("resume" if args.resume else "start", step=start, train_tiles=len(source.pairs),
           val_tiles=len(pairs), trainable=trainable_count, frozen_backbone=frozen_count,
           batch_size=c["batch_size"], micro_batch_size=c["micro_batch_size"],
           schedule_iters=c["max_iters"], data_root=str(args.data_root.resolve()),
           backbone=str(backbone.resolve()), backbone_sha256=recipe["backbone_sha256"])
    # MMEngine logs a rolling mean over its last ten iterations.
    recent_losses = deque(maxlen=10)
    for step in range(start, stop):
        tick = time.monotonic()
        images, labels = source.batch(step, c["batch_size"])
        targets = semantic_targets(labels)
        norms = normalizers(targets, model.head.query_feat.weight.shape[0], c["loss"]["no_object_weight"])
        rng = np.random.default_rng([c["seed"], step, 2])
        # MMEngine PolyLR treats end as exclusive; the last update uses eta_min.
        lr = c["optimizer"]["lr"] * (1 - step / max(1, c["max_iters"] - 1)) ** c["poly_power"]
        opt.lr = lr
        losses = np.zeros((1 + len(model.head.transformer_decoder.layers), 3), np.float64)
        for i in range(0, len(images), c["micro_batch_size"]):
            end = i + c["micro_batch_size"]
            stages = model(jt.array(images[i:end]).stop_grad(), return_stages=True)
            parts = segmentation_losses(stages, targets[i:end], c["loss"], norms, rng)
            values = parts.numpy()
            if not np.isfinite(values).all():
                raise FloatingPointError(f"Non-finite segmentation loss in update {step + 1}")
            losses += values
            opt.backward(parts.sum())
            del stages, parts
        # Jittor counts backward calls; AdamW bias correction uses logical optimizer updates.
        opt.n_step = step + 1
        opt.step()
        jt.sync_all()
        iteration = step + 1
        total_loss = float(losses.sum())
        recent_losses.append(total_loss)
        if iteration == 1 or iteration % c["log_interval"] == 0 or iteration == stop:
            record("train", step=iteration, lr=lr, loss=total_loss, loss_mean10=float(np.mean(recent_losses)),
                   loss_window=len(recent_losses),
                   final_ce_bce_dice=losses[-1].tolist(), auxiliary_loss=float(losses[:-1].sum()),
                   seconds=round(time.monotonic() - tick, 3))
        if iteration % c["val_interval"] == 0 or iteration == stop:
            metrics = evaluate_model(model, pairs, cfg)
            record("val", step=iteration, **metrics)
            if metrics["mIoU"] > best:
                best = metrics["mIoU"]
                atomically_save(model.task_state(), work / ("best_" + cfg["task"] + ".pkl"))
            model.train()
            model.backbone.eval()
        if iteration % c["checkpoint_interval"] == 0 or iteration == stop:
            weights = model.task_state()
            atomically_save(weights, work / (cfg["task"] + ".pkl"))
            save_checkpoint(latest, weights, opt, iteration, best, recipe)
            del weights
            record("checkpoint", step=iteration, best_mIoU=best)


def main():
    args = arguments()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    with (args.work_dir / ".train.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)


if __name__ == "__main__":
    main()
