"""Train the public CrossEarth optical supervised DG baseline on one GPU."""
import math
from pathlib import Path

import jittor as jt
import numpy as np

from crossearth_core.experiment import Experiment, parser
from crossearth_core.training_state import TrainingState, load_weights
from .model import CrossEarth
from crossearth_core.decode_heads.criterion import normalizers, segmentation_losses, semantic_targets


def main():
    cli = parser(__doc__, Path(__file__).parent / "configs/DG/pr2vi_train.json")
    cli.add_argument("--task-init", type=Path, help="Optional fresh adapter and head exported by train_torch")
    args = cli.parse_args()
    exp = Experiment(args, "crossearth_pr2vi")
    jt.flags.use_cuda = 1
    jt.flags.amp_level = 0
    jt.flags.use_tensorcore = 0
    jt.set_global_seed(exp.train["seed"])
    model = CrossEarth(exp.cfg["tile_size"], len(exp.cfg["classes"]))
    backbone = {k: v for k, v in model.backbone.state_dict().items() if not k.startswith("reins.")}
    load_weights(backbone, jt.load(str(exp.backbone)))
    adapter = model.backbone.reins
    bound = math.sqrt(6 / (3 * 16**2 + math.sqrt(1024 * 16)))
    for p in (adapter.learnable_tokens_a, adapter.learnable_tokens_b):
        jt.init.uniform_(p, -bound, bound)
    jt.init.constant_(adapter.scale, 0.001)
    model.decode_head.init_training_weights()
    params = {k: v for k, v in model.named_parameters() if k.startswith(("backbone.reins.", "decode_head."))}
    if args.task_init and not args.test:
        supplied = jt.load(str(args.task_init))
        key = "backbone.reins.scale"
        supplied[key] = supplied[key].reshape(params[key].shape)
        load_weights(params, supplied)
    state = TrainingState(exp, model, params)
    if args.test:
        state.test(args.test, args.output)
        return
    source = exp.source()
    cfg = exp.train["loss"]
    with exp.lock():
        start = state.start(args, args.task_init)
        for completed in range(start, exp.stop):
            if completed == start or completed % exp.train["val_interval"] == 0:
                model.train()
                model.backbone.eval()
                adapter.train()
                for p in params.values():
                    p.start_grad()
            images, labels = source.batch(completed, exp.train["batch_size"])
            targets = semantic_targets(labels)
            rng = np.random.default_rng([exp.train["seed"], completed, 2])
            features = model.backbone(jt.array(images).stop_grad(), adapter=adapter)
            outputs = model.decode_head(features, return_stages=True, query_embed=adapter.queries())
            norms = normalizers(targets, adapter.learnable_tokens_a.shape[1], cfg["no_object_weight"])
            parts = segmentation_losses(outputs, targets, cfg, norms, rng)
            state.finish_update(completed + 1, parts, exp.lr(completed))
            del parts, outputs, features


if __name__ == "__main__":
    main()
