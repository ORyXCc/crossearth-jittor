"""Jittor forward for the 24-layer Earth-Adapter."""
import jittor as jt
from jittor import nn
import numpy as np


def mlp(dim):
    return nn.Sequential(nn.Linear(1024, dim), nn.ReLU(), nn.Linear(dim, 1024))


def low_frequency_mask(side, cutoff_ratio):
    # Move the centered square in fftshift coordinates to cuFFT's coordinates.
    mask = np.zeros((side, side), dtype=np.float32)
    cutoff = int(side * cutoff_ratio // 2)
    centre = side // 2
    mask[centre-cutoff:centre+cutoff, centre-cutoff:centre+cutoff] = 1
    return jt.array(np.fft.ifftshift(mask).copy()).reshape(1, side, side, 1).stop_grad()


def split_frequencies(patches, low_mask):
    batch, count, channels = patches.shape
    h, w = low_mask.shape[1:3]
    if count != h * w:
        raise ValueError(f"Frequency adapters expect a {h}x{w} patch grid")
    spatial = patches.transpose(1, 2).reshape(batch * channels, h, w)
    spectrum = nn.ComplexNumber(spatial).fft2().value

    def reconstruct(mask):
        # The forward/inverse pair has the same scaling as two orthonormal transforms.
        filtered = nn.ComplexNumber(spectrum * mask, is_concat_value=True)
        return filtered.ifft2().real.reshape(batch, channels, count).transpose(1, 2)

    return reconstruct(low_mask), reconstruct(1 - low_mask)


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
