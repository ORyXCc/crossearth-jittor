"""Mask2Former semantic scores and the query predictions used for deep supervision."""
import numpy as np
import jittor as jt
from jittor import nn
from jittor.attention import MultiheadAttention

from .pixel import PixelDecoder, ResidualFFN, tokens


class ResidualAttention(nn.Module):
    def __init__(self):
        self.attn = MultiheadAttention(256, 8, batch_first=True)

    def execute(self, query, key, query_pos, key_pos, mask=None):
        output, _ = self.attn(query + query_pos, key + key_pos, key, attn_mask=mask)
        return query + output


class DecoderLayer(nn.Module):
    def __init__(self):
        self.cross_attn = ResidualAttention()
        self.self_attn = ResidualAttention()
        self.ffn = ResidualFFN(2048)
        self.norms = nn.ModuleList([nn.LayerNorm(256) for _ in range(3)])

    def execute(self, query, memory, pos_q, pos_k, mask):
        query = self.norms[0](self.cross_attn(query, memory, pos_q, pos_k, mask))
        query = self.norms[1](self.self_attn(query, query, pos_q, pos_q))
        return self.norms[2](self.ffn(query))


class QueryDecoder(nn.Module):
    def __init__(self):
        self.layers = nn.ModuleList([DecoderLayer() for _ in range(9)])
        self.post_norm = nn.LayerNorm(256)


class Mask2FormerHead(nn.Module):
    def __init__(self, num_classes=6, *, linked_queries=False):
        self.num_classes = num_classes
        self.pixel_decoder = PixelDecoder()
        self.transformer_decoder = QueryDecoder()
        self.linked_queries = linked_queries
        if linked_queries:
            self.querys2feat = nn.Linear(256, 256)
        else:
            self.query_embed = nn.Embedding(100, 256)
            self.query_feat = nn.Embedding(100, 256)
        self.level_embed = nn.Embedding(3, 256)
        self.cls_embed = nn.Linear(256, num_classes + 1)
        self.mask_embed = nn.Sequential(nn.Linear(256,256), nn.ReLU(), nn.Linear(256,256),
                                        nn.ReLU(), nn.Linear(256,256))

    def query_outputs(self, query, mask_feature):
        decoded = self.transformer_decoder.post_norm(query)
        classes = self.cls_embed(decoded)
        masks = jt.bmm(self.mask_embed(decoded), mask_feature.flatten(2))
        return classes, masks.reshape(query.shape[0], query.shape[1], *mask_feature.shape[-2:])

    def init_training_weights(self):
        """Apply the MMDetection pixel and query decoder initializers for a fresh head."""
        pixel = self.pixel_decoder
        for conv in pixel.input_convs:
            jt.init.xavier_uniform_(conv.conv.weight)
            jt.init.constant_(conv.conv.bias, 0)
        for conv in [pixel.lateral_convs[0].conv, pixel.output_convs[0].conv, pixel.mask_feature]:
            jt.init.kaiming_uniform_(conv.weight, a=1)
            if conv.bias is not None:
                jt.init.constant_(conv.bias, 0)
        jt.init.gauss_(pixel.level_encoding.weight)
        for decoder in (pixel.encoder, self.transformer_decoder):
            for param in decoder.parameters():
                if param.ndim > 1:
                    jt.init.xavier_gauss_(param)
        # Each head initially samples outwards in its own direction at each of the three levels.
        angles = np.arange(8) * (2 * np.pi / 8)
        directions = np.stack([np.cos(angles), np.sin(angles)], axis=-1)
        directions /= np.abs(directions).max(axis=-1, keepdims=True)
        offsets = directions[:, None, None, :] * np.arange(1, 5)[None, None, :, None]
        offsets = np.tile(offsets, (1, 3, 1, 1)).reshape(-1).astype(np.float32)
        for layer in pixel.encoder.layers:
            attn = layer.self_attn
            jt.init.constant_(attn.sampling_offsets.weight, 0)
            attn.sampling_offsets.bias.assign(jt.array(offsets))
            jt.init.constant_(attn.attention_weights.weight, 0)
            jt.init.constant_(attn.attention_weights.bias, 0)
            for proj in (attn.value_proj, attn.output_proj):
                jt.init.xavier_uniform_(proj.weight)
                jt.init.constant_(proj.bias, 0)

    def execute(self, features, output_size=None, *, diagnostics=None, query_embed=None, return_stages=False):
        mask_feature, memories, positions = self.pixel_decoder(features)
        batch = features[0].shape[0]
        inputs = [tokens(v) + self.level_embed.weight[i] for i,v in enumerate(memories)]
        if self.linked_queries:
            pos_q = query_embed.unsqueeze(0).expand(batch, -1, -1)
            query = self.querys2feat(pos_q)
        else:
            query = self.query_feat.weight.unsqueeze(0).expand(batch, -1, -1)
            pos_q = self.query_embed.weight.unsqueeze(0).expand(batch, -1, -1)
        classes, masks = self.query_outputs(query, mask_feature)
        stages = [classes]
        stage_masks = [masks] if return_stages else []
        for i, layer in enumerate(self.transformer_decoder.layers):
            idx = i % len(memories)
            logits = nn.interpolate(masks, size=memories[idx].shape[-2:], mode="bilinear", align_corners=False)
            blocked = logits.flatten(2).sigmoid() < 0.5
            # Empty foreground for a query: allow it to attend to the whole level.
            blocked = blocked & (blocked.int32().sum(-1, keepdims=True) != blocked.shape[-1])
            mask = blocked.unsqueeze(1).expand(batch,8,-1,-1).reshape(batch*8,query.shape[1],-1)
            query = layer(query, inputs[idx], pos_q, positions[idx], mask)
            classes, masks = self.query_outputs(query, mask_feature)
            stages.append(classes)
            if return_stages:
                stage_masks.append(masks)
        if return_stages:
            return stages, stage_masks
        if output_size is None:
            output_size = (4 * features[0].shape[-2], 4 * features[0].shape[-1])
        pixels = nn.interpolate(masks, size=output_size, mode="bilinear", align_corners=False).sigmoid()
        probabilities = classes.softmax(-1)[:, :, :-1].transpose(1,2)
        scores = jt.bmm(probabilities, pixels.flatten(2)).reshape(batch, self.num_classes, *output_size)
        if diagnostics is not None:
            diagnostics.update(mask_feature=mask_feature, class_logits=classes, mask_logits=masks,
                               stage_classes=jt.stack(stages), scores=scores)
            diagnostics.update({f"memory_{i}":v for i,v in enumerate(memories)})
        return scores

