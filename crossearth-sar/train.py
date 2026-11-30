"""Fine-tune the SAR Mask2Former head on VV labels and evaluate full polarization."""
from pathlib import Path

import jittor as jt
import numpy as np

from crossearth_core.experiment import Experiment, parser
from crossearth_core.training_state import TrainingState, load_weights
from .model import CrossEarthSAR
from crossearth_core.decode_heads.criterion import normalizers, segmentation_losses, semantic_targets


def main():
    cli = parser(__doc__, Path(__file__).parent / "configs/DG/vv2f_train.json")
    exp_args = cli.parse_args()
    exp = Experiment(exp_args, "sar_vv2f")
    jt.flags.use_cuda_managed_allocator = int(exp.cfg["cuda_managed"])
    jt.flags.use_cuda = 1
    jt.flags.amp_level = 0
    jt.flags.use_tensorcore = 0
    jt.set_global_seed(exp.train["seed"])
    cpt = jt.load(str(exp.backbone))
    classes = len(exp.cfg["classes"])
    if tuple(cpt["decode_head.cls_embed.weight"].shape) != (8, 256):
        raise ValueError("VV2F requires the original seven-class CPT source with an eight-row classifier")
    model = CrossEarthSAR(classes, cpt["backbone.blocks.0.mlp.router.weight"].shape[0])
    params = {k: v for k, v in model.named_parameters() if k.startswith("decode_head.")}
    frozen = {"backbone." + k: v for k, v in model.backbone.state_dict().items()}
    load_weights(frozen, {k: v for k, v in cpt.items() if k.startswith("backbone.")})
    model.decode_head.init_training_weights()
    head = {k: v for k, v in cpt.items() if k.startswith("decode_head.")}
    skipped = {k for k in head if k in params and tuple(head[k].shape) != tuple(params[k].shape)}
    if skipped - {"decode_head.cls_embed.weight", "decode_head.cls_embed.bias"}:
        raise ValueError(f"Unexpected mismatched CPT head tensors: {skipped}")
    load_weights({k: v for k, v in params.items() if k not in skipped},
                 {k: v for k, v in head.items() if k not in skipped})
    del cpt, head, frozen
    state = TrainingState(exp, model, params)
    if exp_args.test:
        state.test(exp_args.test, exp_args.output)
        return
    source = exp.source()
    cfg = exp.train["loss"]
    with exp.lock():
        start = state.start(exp_args)
        for completed in range(start, exp.stop):
            if completed == start or completed % exp.train["val_interval"] == 0:
                model.train()
                model.backbone.eval()
                for p in params.values():
                    p.start_grad()
            images, labels = source.batch(completed, exp.train["batch_size"])
            with jt.no_grad():
                features = model.backbone(jt.array(images).stop_grad())
            outputs = model.decode_head(features, return_stages=True)
            targets = semantic_targets(labels)
            rng = np.random.default_rng([exp.train["seed"], completed, 2])
            norms = normalizers(targets, model.decode_head.query_feat.weight.shape[0], cfg["no_object_weight"])
            parts = segmentation_losses(outputs, targets, cfg, norms, rng)
            state.finish_update(completed + 1, parts, exp.lr(completed))
            del outputs, parts, features


if __name__ == "__main__":
    main()
