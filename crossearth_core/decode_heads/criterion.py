"""Semantic Mask2Former matching, point losses and deep supervision for Earth-Adapter DG."""
import numpy as np
from scipy.optimize import linear_sum_assignment
import jittor as jt
from jittor import nn


def semantic_targets(labels):
    targets = []
    for label in labels:
        classes = np.unique(label)
        classes = classes[classes != 255].astype(np.int32)
        masks = (label[None] == classes[:, None, None]).astype(np.float32)
        targets.append((classes, masks))
    return targets


def normalizers(targets, queries, no_object_weight):
    # MaskPseudoSampler counts at least one mask per image, including all-ignore tiles.
    positives = [min(len(classes), queries) for classes, _ in targets]
    positive = sum(positives)
    class_total = positive + (len(targets) * queries - positive) * no_object_weight
    return class_total, sum(max(n, 1) for n in positives)


def sample_points(fields, coords):
    """Sample NCHW fields at N x P x 2 coordinates in [0, 1], returning N x C x P."""
    grid = (2 * coords - 1).unsqueeze(2)
    return nn.grid_sample(fields, grid, mode="bilinear", padding_mode="zeros",
                          align_corners=False).squeeze(-1)


def softplus(x):
    shift = jt.maximum(x, 0).detach()
    return shift + ((-shift).exp() + (x - shift).exp()).log()


def match_queries(classes, masks, labels, gt_masks, cfg, points):
    with jt.no_grad():
        points = jt.array(points)
        pred = sample_points(masks.unsqueeze(0), points)[0]
        truth = sample_points(gt_masks.unsqueeze(0), points)[0]
        cls_cost = -classes.softmax(-1)[:, jt.array(labels)]
        mask_cost = softplus(pred).mean(1, keepdims=True) - (pred @ truth.transpose(0, 1)) / pred.shape[1]
        prob = pred.sigmoid()
        intersection = prob @ truth.transpose(0, 1)
        denominator = prob.sum(1, keepdims=True) + truth.sum(1).unsqueeze(0)
        dice_cost = 1 - (2 * intersection + 1) / (denominator + 1)
        cost = cfg["cls_weight"] * cls_cost + cfg["mask_weight"] * mask_cost + cfg["dice_weight"] * dice_cost
        rows, cols = linear_sum_assignment(cost.numpy())
    return rows.astype(np.int32), cols.astype(np.int32)


def uncertain_points(masks, cfg, rng):
    n, points = masks.shape[0], cfg["num_points"]
    candidates = int(points * cfg["oversample_ratio"])
    important = int(points * cfg["importance_sample_ratio"])
    with jt.no_grad():
        def random_points(count):
            return jt.array(rng.random((n, count, 2), dtype=np.float32))
        coords = random_points(candidates)
        if not important:
            return random_points(points)
        uncertainty = -sample_points(masks.unsqueeze(1), coords)[:, 0].abs()
        _, best = jt.topk(uncertainty, important, dim=1)
        selected = coords.gather(1, best.unsqueeze(-1).expand(-1, -1, 2))
        if important == points:
            return selected
        return jt.concat((selected, random_points(points - important)), dim=1)


def stage_loss(classes, masks, targets, cfg, norms, rng):
    queries, background = classes.shape[1], classes.shape[2] - 1
    target_ids = np.full((len(targets), queries), background, dtype=np.int32)
    matched_masks, matched_gt = [], []
    for i, (labels, gt_masks) in enumerate(targets):
        points = rng.random((1, cfg["num_points"], 2), dtype=np.float32)
        if len(labels):
            truth = jt.array(gt_masks).stop_grad()
            rows, cols = match_queries(classes[i], masks[i], labels, truth, cfg, points)
            target_ids[i, rows] = labels[cols]
            matched_masks.append(masks[i][jt.array(rows)])
            matched_gt.append(truth[jt.array(cols)])
    ids = jt.array(target_ids)
    weights = jt.where(ids == background, cfg["no_object_weight"], 1.)
    log_probs = nn.log_softmax(classes, dim=-1)
    cls = -(log_probs.gather(2, ids.unsqueeze(-1)).squeeze(-1) * weights).sum() / norms[0]
    if matched_masks:
        pred = jt.concat(matched_masks, dim=0)
        truth = jt.concat(matched_gt, dim=0)
        coords = uncertain_points(pred, cfg, rng)
        with jt.no_grad():
            tgt = sample_points(truth.unsqueeze(1), coords)[:, 0]
        logits = sample_points(pred.unsqueeze(1), coords)[:, 0]
        prob = logits.sigmoid()
        dice = (1 - (2 * (prob * tgt).sum(1) + 1) / (prob.sum(1) + tgt.sum(1) + 1)).sum() / norms[1]
        bce = (softplus(logits) - logits * tgt).sum() / (norms[1] * cfg["num_points"])
    else:
        bce = dice = masks.sum() * 0.
    return jt.concat([cfg["cls_weight"] * cls, cfg["mask_weight"] * bce, cfg["dice_weight"] * dice])


def segmentation_losses(outputs, targets, cfg, norms, rng):
    """Rows are the initial predictions and nine decoder layers, columns are CE/BCE/Dice."""
    all_classes, all_masks = outputs
    return jt.stack([stage_loss(cls, mask, targets, cfg, norms, rng)
                     for cls, mask in zip(all_classes, all_masks)])
