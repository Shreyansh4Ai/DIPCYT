"""
DIPCYT-X40s — Loss Functions & Hungarian Matcher
=================================================
Implements 4-head size-bucketed Hungarian assignment and composite loss:
  L = λ_coord * L_coord + λ_giou * L_giou + λ_conf * L_focal + λ_shape * L_shape

Details:
  - Size-bucketed matching routes GT to the scale-specialised heads (D1-D4). Text close to
    a size threshold is taught to both neighbouring heads, so neither learns to reject it;
    the resulting duplicates are removed at inference (eval.suppress_duplicates).
  - Scores are trained to predict the IoU of their polygon (varifocal loss), or plain
    text/no-text focal loss with quality_scores=False.
  - Normalised by the number of matched instances (DETR convention).
  - Queries falling in ignore regions are not penalised.
  - Differentiable convexity penalty against self-intersecting polygons.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple, Any

import shapely
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

from .config import LossConfig, MatcherConfig


def _poly_to_box(polys: torch.Tensor) -> torch.Tensor:
    """Extracts axis-aligned bounding box [xmin, ymin, xmax, ymax] from polygon vertices."""
    xmin = polys[..., 0].min(dim=-1)[0]
    ymin = polys[..., 1].min(dim=-1)[0]
    xmax = polys[..., 0].max(dim=-1)[0]
    ymax = polys[..., 1].max(dim=-1)[0]
    return torch.stack([xmin, ymin, xmax, ymax], dim=-1)


def _box_cxcywh(boxes: torch.Tensor) -> torch.Tensor:
    """Converts [x1, y1, x2, y2] to [cx, cy, w, h]."""
    x1, y1, x2, y2 = boxes.unbind(-1)
    return torch.stack([(x1 + x2) / 2, (y1 + y2) / 2, (x2 - x1), (y2 - y1)], dim=-1)


def _pairwise_giou(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    """Pairwise Generalized IoU between N boxes and M boxes."""
    b1_x1, b1_y1, b1_x2, b1_y2 = boxes1.unbind(-1)
    b2_x1, b2_y1, b2_x2, b2_y2 = boxes2.unbind(-1)

    inter_x1 = torch.max(b1_x1[:, None], b2_x1[None, :])
    inter_y1 = torch.max(b1_y1[:, None], b2_y1[None, :])
    inter_x2 = torch.min(b1_x2[:, None], b2_x2[None, :])
    inter_y2 = torch.min(b1_y2[:, None], b2_y2[None, :])

    inter_area = torch.clamp(inter_x2 - inter_x1, min=0) * torch.clamp(inter_y2 - inter_y1, min=0)
    area1 = (b1_x2 - b1_x1) * (b1_y2 - b1_y1)
    area2 = (b2_x2 - b2_x1) * (b2_y2 - b2_y1)
    union_area = area1[:, None] + area2[None, :] - inter_area
    iou = inter_area / torch.clamp(union_area, min=1e-6)

    enc_x1 = torch.min(b1_x1[:, None], b2_x1[None, :])
    enc_y1 = torch.min(b1_y1[:, None], b2_y1[None, :])
    enc_x2 = torch.max(b1_x2[:, None], b2_x2[None, :])
    enc_y2 = torch.max(b1_y2[:, None], b2_y2[None, :])
    enc_area = torch.clamp(enc_x2 - enc_x1, min=0) * torch.clamp(enc_y2 - enc_y1, min=0)

    giou = iou - (enc_area - union_area) / torch.clamp(enc_area, min=1e-6)
    return giou


def _giou_loss_matched(pred_coords: torch.Tensor, gt_coords: torch.Tensor) -> torch.Tensor:
    """GIoU loss (1 - GIoU) for matched prediction and ground truth polygons."""
    pred_boxes = _poly_to_box(pred_coords)
    gt_boxes   = _poly_to_box(gt_coords)
    b1_x1, b1_y1, b1_x2, b1_y2 = pred_boxes.unbind(-1)
    b2_x1, b2_y1, b2_x2, b2_y2 = gt_boxes.unbind(-1)

    inter_x1 = torch.max(b1_x1, b2_x1)
    inter_y1 = torch.max(b1_y1, b2_y1)
    inter_x2 = torch.min(b1_x2, b2_x2)
    inter_y2 = torch.min(b1_y2, b2_y2)

    inter_area = torch.clamp(inter_x2 - inter_x1, min=0) * torch.clamp(inter_y2 - inter_y1, min=0)
    area1 = (b1_x2 - b1_x1) * (b1_y2 - b1_y1)
    area2 = (b2_x2 - b2_x1) * (b2_y2 - b2_y1)
    union_area = area1 + area2 - inter_area
    iou = inter_area / torch.clamp(union_area, min=1e-6)

    enc_x1 = torch.min(b1_x1, b2_x1)
    enc_y1 = torch.min(b1_y1, b2_y1)
    enc_x2 = torch.max(b1_x2, b2_x2)
    enc_y2 = torch.max(b1_y2, b2_y2)
    enc_area = torch.clamp(enc_x2 - enc_x1, min=0) * torch.clamp(enc_y2 - enc_y1, min=0)

    giou = iou - (enc_area - union_area) / torch.clamp(enc_area, min=1e-6)
    return (1.0 - giou).mean()


def _polygon_shape_penalty(polys: torch.Tensor) -> torch.Tensor:
    """Differentiable convexity penalty. Vertices are ordered clockwise (in image
    coordinates), so every turn should have a non-negative sine."""
    if polys.shape[0] == 0 or polys.shape[1] < 3:
        return polys.sum() * 0.0
    e1 = polys - torch.roll(polys, 1, dims=1)
    e2 = torch.roll(polys, -1, dims=1) - polys
    cross = e1[..., 0] * e2[..., 1] - e1[..., 1] * e2[..., 0]
    norm = (e1.pow(2).sum(-1).clamp(min=1e-8) * e2.pow(2).sum(-1).clamp(min=1e-8)).sqrt()
    return F.relu(-cross / norm).mean()


def _in_ignore_region(pred_boxes: torch.Tensor, ignore_boxes: torch.Tensor,
                      threshold: float = 0.5) -> torch.Tensor:
    """True for predicted boxes mostly covered by an ignore region."""
    lt = torch.max(pred_boxes[:, None, :2], ignore_boxes[None, :, :2])
    rb = torch.min(pred_boxes[:, None, 2:], ignore_boxes[None, :, 2:])
    inter = (rb - lt).clamp(min=0).prod(-1)
    area = (pred_boxes[:, 2:] - pred_boxes[:, :2]).clamp(min=0).prod(-1)
    return (inter / area[:, None].clamp(min=1e-8)).amax(dim=1) > threshold


@torch.no_grad()
def _matched_iou(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    """IoU of the convex hulls of matched polygon pairs: (N, P, 2) x 2 -> (N,)."""
    a = shapely.convex_hull(shapely.multipoints(pred.double().cpu().numpy()))
    b = shapely.convex_hull(shapely.multipoints(gt.double().cpu().numpy()))
    inter = shapely.area(shapely.intersection(a, b))
    union = shapely.area(a) + shapely.area(b) - inter
    return torch.as_tensor(inter / union.clip(min=1e-12), dtype=pred.dtype,
                           device=pred.device).clamp(0.0, 1.0)


class PolygonHungarianLoss(nn.Module):
    """
    Set-prediction loss for 4 multi-scale polygon heads (D1-D4). Ground truth is routed
    to a head by size, then matched one-to-one inside that head (Hungarian). The same
    loss is applied to every decoder layer and to the per-cell proposals.
    """
    def __init__(
        self,
        loss_cfg: Optional[LossConfig] = None,
        matcher_cfg: Optional[MatcherConfig] = None,
    ):
        super().__init__()
        loss_cfg = loss_cfg or LossConfig()
        matcher_cfg = matcher_cfg or MatcherConfig()

        self.lambda_coord = loss_cfg.lambda_coord
        self.lambda_giou  = loss_cfg.lambda_giou
        self.lambda_conf  = loss_cfg.lambda_conf
        self.lambda_shape = loss_cfg.lambda_shape
        self.focal_alpha  = loss_cfg.focal_alpha
        self.focal_gamma  = loss_cfg.focal_gamma
        self.quality_scores = loss_cfg.quality_scores
        self.quality_alpha  = loss_cfg.quality_alpha

        self.class_cost_weight  = matcher_cfg.class_cost_weight
        self.center_cost_weight = matcher_cfg.center_cost_weight
        self.size_cost_weight   = matcher_cfg.size_cost_weight
        self.giou_cost_weight   = matcher_cfg.giou_cost_weight
        self.bucket_thresholds  = matcher_cfg.bucket_thresholds
        self.bucket_overlap     = matcher_cfg.bucket_overlap

        self.reset_log()

    def reset_log(self) -> None:
        self._log_coord = 0.0
        self._log_conf  = 0.0
        self._log_pos   = 0.0
        self._log_neg   = 0.0
        self._log_n     = 0

    def get_log(self) -> Tuple[float, float, float, float]:
        n = max(self._log_n, 1)
        return (self._log_coord / n, self._log_conf / n,
                self._log_pos / n, self._log_neg / n)

    def _focal(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        p = torch.sigmoid(logits)
        ce = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
        p_t = p * targets + (1.0 - p) * (1.0 - targets)
        alpha_t = self.focal_alpha * targets + (1.0 - self.focal_alpha) * (1.0 - targets)
        return alpha_t * (1.0 - p_t) ** self.focal_gamma * ce

    def _varifocal(self, logits: torch.Tensor, quality: torch.Tensor,
                   positive: torch.Tensor) -> torch.Tensor:
        """Positives: cross-entropy towards their IoU. Negatives: focal-weighted."""
        weight = torch.where(positive, quality.clamp(min=0.1),
                             self.quality_alpha * logits.detach().sigmoid() ** self.focal_gamma)
        return weight * F.binary_cross_entropy_with_logits(logits, quality, reduction='none')

    @torch.no_grad()
    def _match(self, logits: torch.Tensor, coords: torch.Tensor,
               gt_polys: torch.Tensor, head_sizes: List[int]) -> Tuple[torch.Tensor, torch.Tensor]:
        """Matches the queries of one image to its GT, separately in every head.
        Returns (query idx, gt idx); a GT near a size threshold can appear in two heads."""
        gt_boxes = _poly_to_box(gt_polys)
        gt_cxcywh = _box_cxcywh(gt_boxes)
        pred_boxes = _poly_to_box(coords)
        pred_cxcywh = _box_cxcywh(pred_boxes)

        size = gt_cxcywh[:, 2:].amax(dim=1)
        thresholds = torch.tensor(self.bucket_thresholds, device=size.device)
        # lowest and highest head responsible for each GT (equal unless near a threshold)
        low_head  = torch.bucketize(size / self.bucket_overlap, thresholds, right=True)
        high_head = torch.bucketize(size * self.bucket_overlap, thresholds, right=True)

        prob = logits.sigmoid()
        a, g = self.focal_alpha, self.focal_gamma
        class_cost = (a * (1 - prob) ** g * -(prob + 1e-8).log()
                      - (1 - a) * prob ** g * -(1 - prob + 1e-8).log())

        cost = (self.class_cost_weight * class_cost[:, None]
                + self.center_cost_weight * torch.cdist(pred_cxcywh[:, :2], gt_cxcywh[:, :2], p=1)
                + self.size_cost_weight * torch.cdist(pred_cxcywh[:, 2:], gt_cxcywh[:, 2:], p=1)
                + self.giou_cost_weight * (1.0 - _pairwise_giou(pred_boxes, gt_boxes)))
        cost = torch.nan_to_num(cost, nan=1e4, posinf=1e4, neginf=-1e4).cpu().numpy()
        low_head, high_head = low_head.cpu().numpy(), high_head.cpu().numpy()

        rows, cols = [], []
        start = 0
        for head, count in enumerate(head_sizes):
            gt_idx = ((low_head <= head) & (head <= high_head)).nonzero()[0]
            first, start = start, start + count
            if len(gt_idx) == 0:
                continue
            r, c = linear_sum_assignment(cost[first:first + count][:, gt_idx])
            rows.extend((r + first).tolist())
            cols.extend(gt_idx[c].tolist())
        device = logits.device
        return (torch.tensor(rows, dtype=torch.long, device=device),
                torch.tensor(cols, dtype=torch.long, device=device))

    def _layer_loss(self, pred_logits, pred_coords, batch, head_sizes, log: bool):
        conf = pred_coords.sum() * 0.0
        coord, giou, shape = conf.clone(), conf.clone(), conf.clone()
        num_matched = 0
        pos_conf, neg_conf = [], []

        for i, (gt_polys, ignore_boxes) in enumerate(batch):
            logits, coords = pred_logits[i, :, 0], pred_coords[i]
            target = torch.zeros_like(logits)
            positive = torch.zeros_like(logits, dtype=torch.bool)
            counted = torch.ones_like(logits, dtype=torch.bool)
            if len(ignore_boxes):
                counted = ~_in_ignore_region(_poly_to_box(coords.detach()), ignore_boxes)

            if len(gt_polys):
                q, g = self._match(logits.detach(), coords.detach(), gt_polys, head_sizes)
                matched, gts = coords[q], gt_polys[g]
                target[q] = _matched_iou(matched, gts) if self.quality_scores else 1.0
                positive[q] = True
                counted[q] = True
                num_matched += len(q)
                coord = coord + (matched - gts).abs().mean(dim=(1, 2)).sum()
                if len(q):
                    giou = giou + _giou_loss_matched(matched, gts) * len(q)
                    shape = shape + _polygon_shape_penalty(matched) * len(q)

            cls = (self._varifocal(logits, target, positive) if self.quality_scores
                   else self._focal(logits, target))
            conf = conf + (cls * counted).sum()

            if log:
                prob = logits.detach().sigmoid()
                if positive.any():
                    pos_conf.append(prob[positive].mean().item())
                neg_conf.append(prob[~positive].mean().item())

        n = max(num_matched, 1)
        total = (self.lambda_coord * coord + self.lambda_giou * giou
                 + self.lambda_conf * conf + self.lambda_shape * shape) / n
        if log:
            self._log_coord += float(coord.detach()) / n
            self._log_conf  += float(conf.detach()) / n
            self._log_pos   += sum(pos_conf) / max(len(pos_conf), 1)
            self._log_neg   += sum(neg_conf) / max(len(neg_conf), 1)
            self._log_n     += 1
        return total

    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        targets: List[Dict[str, torch.Tensor]],
    ) -> torch.Tensor:
        device = outputs["pred_logits"].device
        batch = []
        for t in targets:
            valid = t["valid_mask"]
            gt = t["polygons"][valid].to(device, dtype=torch.float32)
            if "ignore_mask" in t and t["ignore_mask"].any():
                ignore = t["ignore_polygons"][t["ignore_mask"]].to(device, dtype=torch.float32)
                ignore_boxes = _poly_to_box(ignore)
            else:
                ignore_boxes = gt.new_zeros((0, 4))
            batch.append((gt, ignore_boxes))

        queries = outputs["pred_logits"].shape[1]
        sizes = outputs.get("head_sizes", [queries // 4] * 4)
        layers = [outputs] + list(outputs.get("aux", []))
        if "proposals" in outputs:
            layers.append(outputs["proposals"])
        total = 0.0
        for i, out in enumerate(layers):
            total = total + self._layer_loss(
                out["pred_logits"].float(), out["pred_coords"].float(), batch,
                out.get("head_sizes", sizes), log=(i == 0))
        return total / len(layers)
