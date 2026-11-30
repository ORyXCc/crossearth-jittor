"""Single-GPU CrossEarth-Gate DACS and Fisher training for Potsdam RGB to Vaihingen."""
import argparse
from collections import deque
import fcntl
import hashlib
import json
import os
from pathlib import Path
import time

import jittor as jt
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
from .model import CrossEarthGate
from crossearth_core.tiles import validation_tiles
from crossearth_core.evaluate import evaluate_model
from crossearth_core.decode_heads.criterion import normalizers, segmentation_losses, semantic_targets
from crossearth_core.weights import check_tensors
from .data import DomainPairs, mix_domains
from .fisher import GateAdamW, rank_components


def save(path, payload):
    temporary = path.with_suffix(".tmp.pkl")
    jt.save(payload, str(temporary))
    os.replace(temporary, path)


def snapshot(params):
    return {name: p.numpy() for name, p in params.items()}


def load_task(model, state):
    check_tensors(model.task_variables(), state)
    model.load_parameters(state)


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def training_mode(student, optimizer, winners):
    student.train()
    student.backbone.eval()
    # The native backbone keeps its dropout-enabled AdaptFormer branches in train mode.
    for block in student.backbone.blocks:
        block.adapter1.dropout.train()
    optimizer.activate(winners)


def backward_batch(model, opt, images, labels, cfg, weight, rng):
    targets = semantic_targets(labels)
    norms = normalizers(targets, model.decode_head.query_feat.weight.shape[0], cfg["loss"]["no_object_weight"])
    micro = cfg["micro_batch_size"]
    total = 0.
    for i in range(0, len(images), micro):
        stages = model(jt.array(images[i:i + micro]).stop_grad(), return_stages=True)
        parts = segmentation_losses(stages, targets[i:i + micro], cfg["loss"], norms, rng)
        loss = parts.sum() * weight
        value = float(loss.item())
        if not np.isfinite(value):
            raise FloatingPointError("Non-finite Gate segmentation loss")
        total += value
        opt.backward(loss)
    return total


def train(args):
    cfg = json.loads(args.config.read_text())
    c, work = cfg["train"], args.work_dir
    fisher, dacs = c["fisher"], c["dacs"]
    interval, samples, updates = fisher["update_interval"], fisher["num_samples"], c["max_updates"]
    if min(interval, samples, updates, c["batch_size"], c["micro_batch_size"], c["val_interval_updates"], c["log_interval"]) < 1:
        raise ValueError("Training intervals and batch sizes must be positive")
    if not 1 <= fisher["num_adapters"] <= 24 or not 0 <= dacs["ema_alpha"] < 1:
        raise ValueError("Invalid number of Fisher winners or EMA coefficient")
    if args.val_limit is not None and args.val_limit < 1:
        raise ValueError("Validation limit must be positive")
    cycle = interval + samples
    horizon = updates + updates // interval * samples
    val_interval = c["val_interval_updates"] + c["val_interval_updates"] // interval * samples
    stop = args.stop_after if args.stop_after is not None else horizon
    if not 1 <= stop <= horizon:
        raise ValueError(f"--stop-after must be in [1, {horizon}]")
    jt.flags.use_cuda = 1
    jt.flags.amp_level = 0
    jt.flags.use_tensorcore = 0
    jt.set_global_seed(c["seed"])
    domains = DomainPairs(args.data_root, cfg)
    validation = list(validation_tiles(args.data_root, cfg))[:args.val_limit]
    recipe = dict(config=cfg, val_images=len(validation), backbone_sha256=file_hash(args.backbone))
    latest = work / "latest.pkl"
    if latest.exists() and not args.resume:
        raise FileExistsError(f"{latest} exists. Use --resume or a new output directory")
    student = CrossEarthGate.from_backbone(args.backbone, len(cfg["classes"]), **cfg["adapter"])
    a = cfg["adapter"]
    teacher = CrossEarthGate(len(cfg["classes"]), a["adapter_dim"], a["earth_dim"], a["cutoff_ratio"])
    teacher.load_parameters(student.state_dict())
    teacher.eval()
    task, ema = student.task_variables(), teacher.task_variables()
    opt = GateAdamW(student, c["optimizer"])
    winners, scores = opt.components, np.zeros_like(opt.counts, dtype=np.float64)
    start, update_count, best = 0, 0, -1.
    if args.resume:
        state = jt.load(str(latest))
        if state["version"] != 1 or state["recipe"] != recipe:
            raise ValueError("Checkpoint recipe, validation scope or pretrained backbone differs")
        load_task(student, state["student"])
        load_task(teacher, state["teacher"])
        opt.load_slots(state["adam"])
        start, update_count, best = state["step"], state["updates"], state["best_mIoU"]
        winners, scores = set(state["winners"]), state["scores"]
        del state
    if start >= stop:
        raise ValueError(f"Already at iteration {start}")
    training_mode(student, opt, winners)
    history = deque(maxlen=10)
    (work / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")

    def record(event, **values):
        line = json.dumps(dict(event=event, **values), allow_nan=False)
        print(line, flush=True)
        with (work / "metrics.jsonl").open("a") as f:
            f.write(line + "\n")

    record("resume" if args.resume else "start", step=start, updates=update_count, target_updates=updates,
           raw_iters=horizon, source=len(domains.source), target=len(domains.target), val_images=len(validation),
           batch=c["batch_size"], micro_batch=c["micro_batch_size"], backbone_sha256=recipe["backbone_sha256"])
    for step in range(start, stop):
        begin = time.monotonic()
        itr, phase = step + 1, step % cycle
        # Derive dropout, augmentation and points from an absolute iteration also on resume.
        jt.set_global_seed((c["seed"] + step + 1) % (2**31 - 1))
        rng = np.random.default_rng([c["seed"], step, 2])
        source, labels, target = domains.batch(step)
        lr = c["optimizer"]["lr"] * (1 - step / max(1, horizon - 1)) ** c["poly_power"]
        source_loss = backward_batch(student, opt, source, labels, c, 1., rng)
        mix_loss = 0.
        if step > dacs["start_after"]:
            micro = c["micro_batch_size"]
            with jt.no_grad():
                pseudo = np.concatenate([teacher(jt.array(target[i:i + micro])).numpy().argmax(1).astype(np.uint8)
                                         for i in range(0, len(target), micro)])
            mixed, mixed_labels = mix_domains(source, labels, target, pseudo, rng)
            mix_loss = backward_batch(student, opt, mixed, mixed_labels, c, dacs["mix_weight"], rng)
        probing = phase >= interval
        if probing:
            scores += opt.squared_gradients()
            opt.zero_grad()
            if phase + 1 == cycle:
                winners = rank_components(scores, opt.counts, samples, fisher["num_adapters"])
                record("fisher", step=itr, updates=update_count, winners=sorted(winners))
                scores.fill(0)
                opt.activate(winners)
        else:
            opt.step(lr)
            update_count += 1
            if phase + 1 == interval:
                winners = opt.components
                opt.activate(winners)
        # Frozen pretrained tensors are identical in both models. Track all task tensors,
        # including QKV bias and inactive adapters, on every pass as the reference does.
        alpha = min(1 - 1 / itr, dacs["ema_alpha"])
        with jt.no_grad():
            for name, dest in ema.items():
                dest.update(dest * alpha + task[name] * (1 - alpha))
        jt.sync_all()
        total = source_loss + mix_loss
        history.append(total)
        if itr == 1 or itr % c["log_interval"] == 0 or itr == stop:
            record("train", step=itr, updates=update_count, fisher_probe=probing, lr=lr, loss=total,
                   loss_mean10=float(np.mean(history)), loss_window=len(history), source_loss=source_loss,
                   weighted_mix_loss=mix_loss, seconds=round(time.monotonic() - begin, 3))
        if itr % val_interval == 0 or itr == stop:
            metrics = evaluate_model(student, validation, cfg)
            record("val", step=itr, updates=update_count, **metrics)
            weights = snapshot(task)
            exported = dict(state_dict=weights, cutoff_ratio=a["cutoff_ratio"])
            if metrics["mIoU"] > best:
                best = metrics["mIoU"]
                save(work / "best_gate_pr2vi.pkl", exported)
            save(work / "gate_pr2vi.pkl", exported)
            save(latest, dict(version=1, recipe=recipe, step=itr, updates=update_count, best_mIoU=best,
                              student=weights, teacher=snapshot(ema), adam=opt.save_slots(),
                              winners=sorted(winners), scores=scores))
            del weights, exported
            training_mode(student, opt, winners)
            record("checkpoint", step=itr, updates=update_count, best_mIoU=best)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE / "configs/DA/pr2vi_train.json")
    parser.add_argument("--backbone", type=Path, default=ROOT / "earth-adapter/checkpoints/dinov2_earth_patch16.pth")
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--work-dir", required=True, type=Path)
    parser.add_argument("--stop-after", type=int, help="Absolute dataloader iteration including Fisher probes")
    parser.add_argument("--val-limit", type=int)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    with (args.work_dir / ".train.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        train(args)


if __name__ == "__main__":
    main()
