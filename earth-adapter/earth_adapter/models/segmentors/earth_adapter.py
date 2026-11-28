from pathlib import Path
import jittor as jt
from jittor import nn

from ...weights import check_state
from ..backbones.moa_dino import EarthPatch16
from ..backbones.earth_adapter import EarthAdapter
from ..decode_heads.mask2former import Mask2FormerHead


class EarthSegmenter(nn.Module):
    def __init__(self, config, checkpoint_dir):
        checkpoint_dir = Path(checkpoint_dir)
        self.backbone = EarthPatch16()
        self.adapter = EarthAdapter(**config["adapter"])
        self.head = Mask2FormerHead(num_classes=len(config["classes"]))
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
