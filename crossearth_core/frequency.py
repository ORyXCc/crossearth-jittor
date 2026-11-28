"""Frequency decomposition for Gate and Earth-Adapter patch tokens."""
import jittor as jt
from jittor import nn
import numpy as np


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
