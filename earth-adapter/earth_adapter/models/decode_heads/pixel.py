"""Jittor inference modules for the P2V MSDeformAttnPixelDecoder."""
import math

import jittor as jt
from jittor import nn


def tokens(x):
    return x.flatten(2).transpose(1, 2)


def grid_geometry(height, width):
    """Return normalized cell centres (x,y) and DETR sine encodings (y,x)."""
    yy, xx = jt.index((height, width))
    y, x = yy.float32(), xx.float32()
    centres = jt.stack(((x + 0.5) / width, (y + 0.5) / height), dim=-1).reshape(-1, 2)
    frequencies = 10000.0 ** (jt.arange(64).float32() / 64.0)
    def encode(axis, length):
        angles = ((axis + 1.0) / (length + 1e-6) * (2.0 * math.pi)).unsqueeze(-1) / frequencies
        return jt.stack((angles.sin(), angles.cos()), dim=-1).reshape(height*width, 128)
    return centres, jt.concat((encode(y, height), encode(x, width)), dim=-1).unsqueeze(0)


class ConvGN(nn.Module):
    def __init__(self, in_channels, kernel, bias, relu=False):
        self.conv = nn.Conv2d(in_channels, 256, kernel, padding=kernel//2, bias=bias)
        self.gn = nn.GroupNorm(32, 256)
        self.relu = relu

    def execute(self, x):
        x = self.gn(self.conv(x))
        return nn.relu(x) if self.relu else x


class ResidualFFN(nn.Module):
    def __init__(self, hidden):
        self.layers = nn.Sequential(
            nn.Sequential(nn.Linear(256, hidden), nn.ReLU()), nn.Linear(hidden, 256)
        )

    def execute(self, x):
        return x + self.layers(x)


class DeformableAttention(nn.Module):
    def __init__(self):
        self.value_proj = nn.Linear(256, 256)
        self.sampling_offsets = nn.Linear(256, 8*3*4*2)
        self.attention_weights = nn.Linear(256, 8*3*4)
        self.output_proj = nn.Linear(256, 256)

    def execute(self, query, pos, centres, shapes):
        batch, count, _ = query.shape
        q = query + pos
        values = self.value_proj(query).reshape(batch, count, 8, 32)
        offsets = self.sampling_offsets(q).reshape(batch, count, 8, 3, 4, 2)
        weights = self.attention_weights(q).reshape(batch, count, 8, 12).softmax(-1)
        weights = weights.reshape(batch, count, 8, 3, 4)
        start = 0
        sampled_per_level = []
        for level, (h, w) in enumerate(shapes):
            stop = start + h*w
            feature = values[:, start:stop].permute(0, 2, 3, 1).reshape(batch*8, 32, h, w)
            normalizer = jt.array([w, h]).float32()
            xy = centres.reshape(1, count, 1, 1, 2) + offsets[:, :, :, level] / normalizer
            grid = (2.0 * xy - 1.0).permute(0, 2, 1, 3, 4).reshape(batch*8, count, 4, 2)
            sampled = nn.grid_sample(feature, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
            sampled = sampled.reshape(batch, 8, 32, count, 4).permute(0, 3, 1, 4, 2)
            sampled_per_level.append((sampled * weights[:, :, :, level].unsqueeze(-1)).sum(3))
            start = stop
        output = sum(sampled_per_level).reshape(batch, count, 256)
        return query + self.output_proj(output)


class EncoderLayer(nn.Module):
    def __init__(self):
        self.self_attn = DeformableAttention()
        self.ffn = ResidualFFN(1024)
        self.norms = nn.ModuleList([nn.LayerNorm(256), nn.LayerNorm(256)])

    def execute(self, x, pos, centres, shapes):
        x = self.norms[0](self.self_attn(x, pos, centres, shapes))
        return self.norms[1](self.ffn(x))


class Encoder(nn.Module):
    def __init__(self):
        self.layers = nn.ModuleList([EncoderLayer() for _ in range(6)])

    def execute(self, x, pos, centres, shapes):
        for layer in self.layers:
            x = layer(x, pos, centres, shapes)
        return x


class PixelDecoder(nn.Module):
    def __init__(self):
        self.input_convs = nn.ModuleList([ConvGN(1024, 1, True) for _ in range(3)])
        self.encoder = Encoder()
        self.level_encoding = nn.Embedding(3, 256)
        self.lateral_convs = nn.ModuleList([ConvGN(1024, 1, False)])
        self.output_convs = nn.ModuleList([ConvGN(256, 3, False, relu=True)])
        self.mask_feature = nn.Conv2d(256, 256, 1)

    def execute(self, features):
        if len(features) != 4:
            raise ValueError("Expected four backbone maps ordered by stride 4, 8, 16, 32")
        inputs, positions, centres, shapes, sine = [], [], [], [], []
        for i, projection in enumerate(self.input_convs):
            feat = features[3-i]
            h, w = feat.shape[-2:]
            grid, embedding = grid_geometry(h, w)
            inputs.append(tokens(projection(feat)))
            positions.append(embedding + self.level_encoding.weight[i])
            centres.append(grid)
            shapes.append((h,w))
            sine.append(embedding)
        encoded = self.encoder(jt.concat(inputs,1), jt.concat(positions,1), jt.concat(centres,0), shapes)
        memories = []
        start = 0
        for h, w in shapes:
            level = encoded[:, start:start+h*w].transpose(1, 2)
            memories.append(level.reshape(encoded.shape[0], 256, h, w))
            start += h*w
        lateral = self.lateral_convs[0](features[0])
        fine = nn.interpolate(memories[-1], size=lateral.shape[-2:], mode="bilinear", align_corners=False)
        mask_feature = self.mask_feature(self.output_convs[0](lateral + fine))
        return mask_feature, memories, sine

