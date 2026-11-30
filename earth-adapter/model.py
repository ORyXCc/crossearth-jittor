"""Earth-Adapter segmentation with a frozen DINOv2 backbone and task weights."""
from pathlib import Path
import jittor as jt
from jittor import nn

from crossearth_core.backbones.moa_dino import EarthPatch16
from crossearth_core.decode_heads.mask2former import Mask2FormerHead
from crossearth_core.weights import check_state
from .earth_adapter.models.backbones.earth_adapter import EarthAdapter


class EarthSegmenter(nn.Module):
    tile_size = 512

    def __init__(self, config, checkpoint_dir, *, load_task=True, task_weights=None):
        checkpoint_dir = Path(checkpoint_dir)
        self.num_classes = len(config["classes"])
        self.backbone = EarthPatch16()
        self.adapter = EarthAdapter(**config["adapter"])
        self.head = Mask2FormerHead(num_classes=self.num_classes)
        state = jt.load(str(checkpoint_dir / "dinov2_earth_patch16.pth"))
        check_state(self.backbone, state)
        self.backbone.load_parameters(state)
        if load_task:
            path = task_weights or checkpoint_dir / (config["task"] + ".pth")
            self.load_task_state(jt.load(str(path)))
        else:
            self.head.init_training_weights()

    def task_modules(self):
        return (("backbone.refine_feat.", self.adapter), ("decode_head.", self.head))

    def task_state(self):
        return {prefix + name: param.numpy() for prefix, module in self.task_modules()
                for name, param in module.state_dict().items()}

    def load_task_state(self, state):
        unused = set(state)
        for prefix, module in self.task_modules():
            group = {k[len(prefix):]: value for k, value in state.items() if k.startswith(prefix)}
            check_state(module, group)
            module.load_parameters(group)
            unused.difference_update(prefix + k for k in group)
        if unused:
            raise ValueError(f"Unexpected task weights: {sorted(unused)}")

    def execute(self, image, *, return_stages=False):
        if tuple(image.shape[1:]) != (3, 512, 512):
            raise ValueError("Expected normalized 512x512 RGB tiles")
        return self.head(self.backbone(image, adapter=self.adapter), output_size=(512, 512),
                         return_stages=return_stages)
