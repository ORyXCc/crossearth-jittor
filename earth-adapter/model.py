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

    def __init__(self, config, checkpoint_dir):
        checkpoint_dir = Path(checkpoint_dir)
        self.num_classes = len(config["classes"])
        self.backbone = EarthPatch16()
        self.adapter = EarthAdapter(**config["adapter"])
        self.head = Mask2FormerHead(num_classes=self.num_classes)
        state = jt.load(str(checkpoint_dir / "dinov2_earth_patch16.pth"))
        check_state(self.backbone, state)
        self.backbone.load_parameters(state)
        state = jt.load(str(checkpoint_dir / (config["task"] + ".pth")))
        for prefix, module in [("backbone.refine_feat.", self.adapter), ("decode_head.", self.head)]:
            group = {k[len(prefix):]: state.pop(k) for k in list(state) if k.startswith(prefix)}
            check_state(module, group)
            module.load_parameters(group)
        if state:
            raise ValueError(f"Unexpected task weights: {list(state)}")

    def execute(self, image):
        if tuple(image.shape[1:]) != (3, 512, 512):
            raise ValueError("Expected normalized 512x512 RGB tiles")
        return self.head(self.backbone(image, adapter=self.adapter), output_size=(512, 512))
