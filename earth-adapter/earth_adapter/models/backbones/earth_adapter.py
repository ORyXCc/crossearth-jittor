"""Jittor forward for the 24-layer Earth-Adapter."""
import jittor as jt
from jittor import nn

from crossearth_core.frequency import low_frequency_mask, split_frequencies


def mlp(dim):
    return nn.Sequential(nn.Linear(1024, dim), nn.ReLU(), nn.Linear(dim, 1024))


class EarthAdapter(nn.Module):
    def __init__(self, dim=24, fft_layer=(18, 19, 20, 21, 22, 23), cutoff_ratio=0.3):
        self.fft_layer = tuple(fft_layer)
        self.scale = jt.full((24,), 0.1)
        self.mlp_list1 = nn.ModuleList([mlp(dim) for _ in range(24)])
        self.mlp_list2 = nn.ModuleList([mlp(dim) for _ in range(24)])
        self.mlp_list3 = nn.ModuleList([mlp(dim) for _ in range(24)])
        self.router = nn.ModuleList([nn.Linear(1024, 3) for _ in range(24)])
        self._low_mask = low_frequency_mask(32, cutoff_ratio)

    def decompose_fft(self, patches):
        return split_frequencies(patches, self._low_mask)

    def execute(self, tokens, layer, *, diagnostics=None):
        cls, patches = tokens[:, :1], tokens[:, 1:]
        spatial = self.mlp_list1[layer](patches)
        if layer in self.fft_layer:
            low, high = self.decompose_fft(patches)
            low_update = self.mlp_list2[layer](low)
            high_update = self.mlp_list3[layer](high)
            gate = nn.softmax(self.router[layer](patches), dim=-1)
            delta = gate[:, :, :1] * spatial + gate[:, :, 1:2] * low_update + gate[:, :, 2:3] * high_update
            if diagnostics is not None:
                diagnostics.update(low=low, high=high, branch_low=low_update,
                                   branch_high=high_update, gate=gate)
        else:
            delta = spatial
        out = patches + self.scale[layer] * delta
        if diagnostics is not None:
            diagnostics.update(branch_spatial=spatial, output=out, cls=cls)
        return jt.concat((cls, out), dim=1)
