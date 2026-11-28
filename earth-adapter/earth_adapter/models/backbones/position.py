import math

import jittor as jt
from jittor import nn


def official_positions(self, tokens, height, width):
    """Use Meta's half-pixel coordinates and its noninteger scale factors."""
    side = math.isqrt(self.pos_embed.shape[1] - 1)
    h, w = height // self.patch_size, width // self.patch_size
    if h == w == side:
        return self.pos_embed
    grid = self.pos_embed[:, 1:].reshape(1, side, side, self.embed_dim).permute(0, 3, 1, 2)
    batch, channel, row, col = jt.index((1, self.embed_dim, h, w))
    y = (row.float32() + 0.5) * (side / (h + self.interpolate_offset)) - 0.5
    x = (col.float32() + 0.5) * (side / (w + self.interpolate_offset)) - 0.5
    # Jittor 1.3.11's bicubic sampler accepts explicit source coordinates.
    # Its higher-level resize() instead derives the scale from integer sizes.
    sampled = nn._interpolate(grid, y, x, (batch, channel), "bicubic")
    pos = sampled.flatten(2).transpose(1, 2)
    return jt.concat((self.pos_embed[:, :1], pos), dim=1).cast(tokens.dtype)
