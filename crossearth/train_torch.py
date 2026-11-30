"""Original PyTorch/MMEngine Runner for the paired optical CrossEarth supervised experiment."""
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch
from mmengine.config import Config
from mmengine.hooks import Hook
from mmengine.runner import Runner, set_random_seed
from mmengine.structures import PixelData
from mmseg.registry import DATASETS, MODELS
from mmseg.structures import SegDataSample
from torch.utils.data import Dataset

from crossearth_core.experiment import Experiment, ROOT, atomic_path, parser, write_json
from crossearth_core.source_tiles import TileBatches
from crossearth_core.tiles import load_tile, validation_tiles


@DATASETS.register_module()
class CrossEarthReferenceTiles(Dataset):
    """Give MMSeg the same normalized images, labels and draw order as Jittor."""
    def __init__(self, recipe, root, training, limit=None):
        self.recipe = recipe
        self.training = training
        self.metainfo = {"classes": tuple(recipe["classes"])}
        if training:
            self.source = TileBatches(Path(root), recipe)
        else:
            self.pairs = list(validation_tiles(Path(root), recipe["val"]))[:limit]

    def __len__(self):
        return self.recipe["train"]["max_iters"] if self.training else len(self.pairs)

    def __getitem__(self, index):
        if self.training:
            images, labels = self.source.batch(index, 1)
            x, gt = images[0], labels[0]
            name = str(index)
        else:
            image, mask = self.pairs[index]
            images, gt = load_tile(image, mask, self.recipe)
            x, name = images[0], str(image)
        shape = tuple(gt.shape)
        sample = SegDataSample(metainfo=dict(img_path=name, ori_shape=shape, img_shape=shape,
                                              pad_shape=shape, scale_factor=(1., 1.)))
        sample.gt_sem_seg = PixelData(data=torch.from_numpy(gt[None].astype(np.int64)))
        return dict(inputs=torch.from_numpy(x), data_samples=sample)


class ReferenceMetrics(Hook):
    def __init__(self, exp, args):
        self.exp, self.args = exp, args

    def before_train(self, runner):
        if self.args.resume:
            self.exp.trim_history(runner.iter)
        self.exp.record("resume" if self.args.resume else "start", runner.iter,
                        train_tiles=self.exp.train["tiles"], val_tiles=len(self.exp.pairs), batch_size=1)

    def before_train_iter(self, runner, batch_idx, data_batch=None):
        self.lr = runner.optim_wrapper.param_groups[0]["lr"]
        # Reproduce native Mask2Former point sampling even across an interrupted run.
        seed = np.random.SeedSequence([self.exp.train["seed"], runner.iter, 2]).generate_state(1)[0]
        torch.manual_seed(int(seed))

    def after_train_iter(self, runner, batch_idx, data_batch=None, outputs=None):
        loss = float(outputs["loss"])
        if not np.isfinite(loss):
            raise FloatingPointError(f"Non-finite native loss at {runner.iter+1}")
        self.exp.record("train", runner.iter + 1, loss=loss, lr=self.lr)

    def before_val_epoch(self, runner):
        count = len(self.exp.cfg["classes"])
        self.hist = np.zeros((count, count), np.int64)
        self.images = 0

    before_test_epoch = before_val_epoch

    def after_val_iter(self, runner, batch_idx, data_batch=None, outputs=None):
        n = len(self.hist)
        for item in outputs:
            gt = item.gt_sem_seg.data.cpu().numpy().reshape(-1)
            pred = item.pred_sem_seg.data.cpu().numpy().reshape(-1)
            valid = gt != 255
            self.hist += np.bincount(n*gt[valid].astype(np.int64) + pred[valid], minlength=n*n).reshape(n, n)
            self.images += 1

    after_test_iter = after_val_iter

    def result(self, metrics):
        intersection = self.hist.diagonal()
        union = self.hist.sum(0) + self.hist.sum(1) - intersection
        active = union > 0
        iou = intersection * 100. / np.maximum(union, 1)
        mean = float(iou[active].mean())
        if self.images != len(self.exp.pairs) or not np.isclose(mean, metrics["mIoU"], atol=.006):
            raise ValueError("Confusion-matrix result differs from the native IoUMetric or target size")
        return dict(images=self.images, mIoU=mean, valid_pixels=int(self.hist.sum()),
                    class_IoU={k:float(v) if a else None for k,v,a in zip(self.exp.cfg["classes"],iou,active)},
                    confusion_matrix=self.hist.tolist())

    def after_val_epoch(self, runner, metrics=None):
        self.exp.record("val", runner.iter, **self.result(metrics))

    def after_test_epoch(self, runner, metrics=None):
        result = self.result(metrics)
        result["step"] = self.args.test_step
        write_json(self.args.output or self.exp.work / "test.json", result)


def main():
    cli = parser(__doc__, Path(__file__).parent / "configs/DG/pr2vi_train.json")
    cli.add_argument("--torch-repo", type=Path, default=ROOT.parent / "CrossEarth")
    cli.add_argument("--task-init", type=Path, help="Fresh common adapter/head initialization")
    cli.add_argument("--export-init", type=Path, help="Export the native freshly initialized parameters and exit")
    args = cli.parse_args()
    args.config, args.work_dir = args.config.resolve(), args.work_dir.resolve()
    for name in ("data_root","train_root","val_root","backbone","task_init","test","export_init","output"):
        value = getattr(args,name)
        if value is not None:
            setattr(args,name,value.resolve())
    repo = args.torch_repo.resolve()
    sys.path.insert(0, str(repo))
    os.chdir(repo)
    import CrossEarth
    import rs_dataset
    from mmdet.utils import register_all_modules as det_modules
    from mmseg.utils import register_all_modules as seg_modules
    det_modules(init_default_scope=False)
    seg_modules(init_default_scope=True)
    exp = Experiment(args, "crossearth_pr2vi")
    cfg = Config.fromfile(str(repo / "configs/CrossEarth_dinov2/CrossEarth_dinov2_mask2former_512x512_bs1x4.py"))
    c = exp.train
    if c["batch_size"] != 1:
        raise ValueError("This paired native recipe uses one source image per update")
    n = len(exp.cfg["classes"])
    cfg.model.backbone.init_cfg.checkpoint = str(exp.backbone)
    cfg.model.decode_head.num_classes = n
    cfg.model.decode_head.loss_cls.class_weight = [1.] * n + [c["loss"]["no_object_weight"]]
    loss = c["loss"]
    cfg.model.decode_head.loss_cls.loss_weight = loss["cls_weight"]
    cfg.model.decode_head.loss_mask.loss_weight = loss["mask_weight"]
    cfg.model.decode_head.loss_dice.loss_weight = loss["dice_weight"]
    for key in ("num_points","oversample_ratio","importance_sample_ratio"):
        cfg.model.decode_head.train_cfg[key] = loss[key]
    for cost, key in zip(cfg.model.decode_head.train_cfg.assigner.match_costs, ("cls_weight","mask_weight","dice_weight")):
        cost.weight = loss[key]
    cfg.model.data_preprocessor.update(mean=None, std=None, bgr_to_rgb=False)
    cfg.randomness = dict(seed=c["seed"])
    cfg.optim_wrapper.optimizer.update(**c["optimizer"])
    cfg.param_scheduler = [dict(type="PolyLR", eta_min=0., power=c["poly_power"], begin=0,
                                end=c["poly_end"], by_epoch=False)]
    if args.export_init:
        if args.export_init.exists():
            raise FileExistsError(args.export_init)
        set_random_seed(c["seed"])
        model = MODELS.build(cfg.model)
        model.init_weights()
        params = {k:torch.from_numpy(v.detach().cpu().contiguous().numpy()) for k,v in model.state_dict().items()
                  if k.startswith(("backbone.reins.", "decode_head."))}
        assert "backbone.reins.learnable_tokens_a" in params and "decode_head.cls_embed.weight" in params
        with atomic_path(args.export_init) as temp:
            torch.save(params, str(temp))
        print(f"Exported {len(params)} freshly initialized adapter and head tensors", flush=True)
        return

    def loader(training):
        return dict(batch_size=1, num_workers=0, persistent_workers=False,
                    sampler=dict(type="InfiniteSampler" if training else "DefaultSampler", shuffle=False),
                    dataset=dict(type="CrossEarthReferenceTiles", recipe=exp.cfg, training=training,
                                 root=str(exp.train_root if training else exp.val_root),
                                 limit=None if training else len(exp.pairs)))

    cfg.train_dataloader, cfg.val_dataloader = loader(True), loader(False)
    cfg.test_dataloader = cfg.val_dataloader
    cfg.val_evaluator = cfg.test_evaluator = dict(type="IoUMetric", iou_metrics=["mIoU"])
    cfg.train_cfg.update(max_iters=exp.stop,val_interval=min(c["val_interval"],exp.stop))
    cfg.default_hooks.checkpoint.update(interval=min(c["checkpoint_interval"],exp.stop),max_keep_ckpts=3,save_last=True)
    cfg.default_hooks.logger.interval = c["log_interval"]
    cfg.visualizer = dict(type="SegLocalVisualizer", vis_backends=[dict(type="LocalVisBackend")], name="visualizer")
    cfg.launcher, cfg.work_dir = "none", str(exp.work)
    cfg.load_from = str(args.test) if args.test else (str(args.task_init) if args.task_init and not args.resume else None)
    cfg.resume = args.resume
    with exp.lock():
        if not args.test:
            recipe = exp.recipe(args.task_init)
            saved = exp.work / "recipe.json"
            if args.resume:
                if json.loads(saved.read_text()) != recipe or not (exp.work/"last_checkpoint").exists():
                    raise ValueError("Matching native recipe and checkpoint required for resume")
            elif (exp.work/"metrics.jsonl").exists():
                raise FileExistsError("Use a new work directory or --resume")
            write_json(saved, recipe)
        runner = Runner.from_cfg(cfg)
        runner.register_hook(ReferenceMetrics(exp,args))
        if args.test:
            args.test_step = torch.load(str(args.test), map_location="cpu", mmap=True,
                                        weights_only=False)["meta"]["iter"]
            runner.model.init_weights()
            runner.test()
        else:
            runner.train()


if __name__ == "__main__":
    main()
