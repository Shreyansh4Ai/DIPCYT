"""
DIPCYT-X40s — Evaluation & Metrics
===================================
Implements:
  1. Polygon IoU via Shapely (with buffer(0) / convex-hull fallback for topological safety)
  2. Instance-level Precision, Recall, F1 (IoU >= 0.5)
  3. Paper's raster pixel-area overlap metric (Sec 4.1, Eqs 8-10)
  4. Confidence threshold sweep (best-F1 finder)
  5. Detection / E2E H-mean calculation
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple, Any

import cv2
import numpy as np
import shapely
import torch
import torch.nn as nn
from shapely.geometry import Polygon as ShapelyPoly, MultiPoint
from tqdm import tqdm


def polygon_iou(poly1: np.ndarray, poly2: np.ndarray) -> float:
    """
    Computes IoU between two polygons using Shapely with fast AABB bounding box pre-filtering.
    Topologically safe: handles self-intersecting or degenerated polygons
    using buffer(0) or convex hull fallback.
    """
    if len(poly1) < 3 or len(poly2) < 3:
        return 0.0

    min1 = poly1.min(axis=0)
    max1 = poly1.max(axis=0)
    min2 = poly2.min(axis=0)
    max2 = poly2.max(axis=0)

    if (max1[0] < min2[0] or min1[0] > max2[0] or
        max1[1] < min2[1] or min1[1] > max2[1]):
        return 0.0

    try:
        p1 = ShapelyPoly(poly1)
        p2 = ShapelyPoly(poly2)

        if not p1.is_valid:
            p1 = p1.buffer(0)
            if not p1.is_valid:
                p1 = MultiPoint(poly1).convex_hull

        if not p2.is_valid:
            p2 = p2.buffer(0)
            if not p2.is_valid:
                p2 = MultiPoint(poly2).convex_hull

        if p1.area <= 1e-8 or p2.area <= 1e-8:
            return 0.0

        inter = p1.intersection(p2).area
        union = p1.area + p2.area - inter
        return float(inter / union) if union > 1e-8 else 0.0
    except Exception:
        return 0.0


def _covered_by(pred: np.ndarray, region: np.ndarray) -> float:
    """Fraction of the prediction's area lying inside `region`."""
    try:
        p = ShapelyPoly(pred).buffer(0)
        r = ShapelyPoly(region).buffer(0)
        return p.intersection(r).area / p.area if p.area > 1e-10 else 0.0
    except Exception:
        return 0.0


def evaluate_instance_metrics(
    all_preds: List[np.ndarray],
    all_gts: List[np.ndarray],
    iou_threshold: float = 0.5,
    all_ignores: Optional[List[np.ndarray]] = None,
) -> Dict[str, float]:
    """
    Matches predictions to ground truth polygons greedily per image. Unmatched
    predictions lying mostly in an ignore region are not counted as false positives.
    Returns precision, recall, f1, tp, fp, fn.
    """
    tp = fp = fn = 0

    if all_ignores is None:
        all_ignores = [[]] * len(all_preds)

    def false_positives(preds, matched, ignores) -> int:
        return sum(1 for i, p in enumerate(preds)
                   if i not in matched and not any(_covered_by(p, g) > 0.5 for g in ignores))

    for preds, gts, ignores in zip(all_preds, all_gts, all_ignores):
        num_preds = len(preds)
        num_gts   = len(gts)

        if num_gts == 0:
            fp += false_positives(preds, set(), ignores)
            continue
        if num_preds == 0:
            fn += num_gts
            continue

        iou_matrix = np.zeros((num_preds, num_gts), dtype=np.float32)
        for i, p in enumerate(preds):
            for j, g in enumerate(gts):
                iou_matrix[i, j] = polygon_iou(p, g)

        matched_gt = set()
        matched_pred = set()

        if num_preds > 0 and num_gts > 0:
            flat_indices = np.argsort(-iou_matrix, axis=None)
            for flat_idx in flat_indices:
                p_idx, g_idx = np.unravel_index(flat_idx, iou_matrix.shape)
                if iou_matrix[p_idx, g_idx] < iou_threshold:
                    break
                if p_idx not in matched_pred and g_idx not in matched_gt:
                    matched_pred.add(p_idx)
                    matched_gt.add(g_idx)

        current_tp = len(matched_gt)
        tp += current_tp
        fp += false_positives(preds, matched_pred, ignores)
        fn += num_gts - current_tp

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1        = (2 * precision * recall / (precision + recall)
                 if (precision + recall) > 0 else 0.0)

    return {
        "precision": float(precision),
        "recall":    float(recall),
        "f1":        float(f1),
        "tp":        int(tp),
        "fp":        int(fp),
        "fn":        int(fn),
    }


@torch.no_grad()
def evaluate_area_metric(
    model: nn.Module,
    loader: Any,
    device: torch.device,
    conf_thresh: float = 0.3,
    render_size: int = 640,
) -> Dict[str, float]:
    """
    Paper's pixel-area overlap metric (Eqs 8-10):
    P = sum|pred & GT| / sum|pred|, R = sum|pred & GT| / sum|GT|, F = 2PR / (P+R)
    """
    model.eval()
    inter = pred_area = gt_area = 0.0

    for imgs, targets in loader:
        imgs = imgs.to(device, dtype=torch.float32)
        out = model(imgs)
        scores = torch.sigmoid(out["pred_logits"][:, :, 0]).cpu().numpy()
        coords = out["pred_coords"].cpu().numpy()

        for b in range(len(targets)):
            pm = np.zeros((render_size, render_size), np.uint8)
            gm = np.zeros((render_size, render_size), np.uint8)

            keep = scores[b] > conf_thresh
            for poly in coords[b][keep]:
                pts = (poly * render_size).astype(np.int32)
                cv2.fillPoly(pm, [pts], 1)

            vm = targets[b]["valid_mask"].cpu().numpy()
            for poly in targets[b]["polygons"].cpu().numpy()[vm]:
                pts = (poly * render_size).astype(np.int32)
                cv2.fillPoly(gm, [pts], 1)

            inter += float((pm & gm).sum())
            pred_area += float(pm.sum())
            gt_area += float(gm.sum())

    P = inter / (pred_area + 1e-9)
    R = inter / (gt_area + 1e-9)
    F = 2 * P * R / (P + R + 1e-9) if (P + R) > 0 else 0.0

    return {
        "area_precision": float(P),
        "area_recall":    float(R),
        "area_f1":        float(F),
    }


def suppress_duplicates(scores: np.ndarray, polys: np.ndarray, iou: float = 0.5) -> np.ndarray:
    """Polygon NMS. Returns the indices to keep, best score first. Needed because text near
    a size threshold is detected by two heads."""
    order = np.argsort(-scores)
    if len(order) < 2:
        return order
    hulls = shapely.convex_hull(shapely.multipoints(polys[order].astype(np.float64)))
    areas = shapely.area(hulls)
    i, j = shapely.STRtree(hulls).query(hulls, predicate="intersects")
    pair = i < j                                   # i has the higher score
    i, j = i[pair], j[pair]
    inter = shapely.area(shapely.intersection(hulls[i], hulls[j]))
    overlap = inter / (areas[i] + areas[j] - inter).clip(min=1e-12) > iou
    removed = np.zeros(len(order), dtype=bool)
    for a, b in sorted(zip(i[overlap].tolist(), j[overlap].tolist())):
        if not removed[a]:
            removed[b] = True
    return order[~removed]


@torch.no_grad()
def _collect_predictions(model: nn.Module, loader: Any, device: torch.device,
                         min_score: float) -> list:
    """Runs inference once. Returns (scores, polygons, gts, ignores) per image, with
    duplicate polygons removed."""
    model.eval()
    use_amp = device.type == "cuda"
    cached = []
    for images, targets in loader:
        images = images.to(device, dtype=torch.float32, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.float16):
            outputs = model(images)
        scores = torch.sigmoid(outputs["pred_logits"][:, :, 0].float()).cpu().numpy()
        coords = outputs["pred_coords"].float().cpu().numpy()

        for b, t in enumerate(targets):
            keep = np.nonzero(scores[b] > min_score)[0]
            keep = keep[suppress_duplicates(scores[b][keep], coords[b][keep])]
            gts = t["polygons"][t["valid_mask"]].numpy()
            ignores = (t["ignore_polygons"][t["ignore_mask"]].numpy()
                       if "ignore_mask" in t else gts[:0])
            cached.append((scores[b][keep], coords[b][keep], gts, ignores))
    return cached


def _sweep(cached: list, thresholds: List[float], iou_threshold: float) -> List[dict]:
    """Instance metrics at every threshold, computing each polygon IoU only once."""
    results = []
    prepared = []
    for scores, polys, gts, ignores in cached:
        iou = np.array([[polygon_iou(p, g) for g in gts] for p in polys],
                       dtype=np.float32).reshape(len(polys), len(gts))
        ignored = np.array([any(_covered_by(p, r) > 0.5 for r in ignores) for p in polys],
                           dtype=bool)
        prepared.append((scores, iou, ignored, len(gts)))

    for thr in thresholds:
        tp = fp = fn = 0
        for scores, iou, ignored, num_gts in prepared:
            idx = np.nonzero(scores > thr)[0]
            sub = iou[idx]
            used_p, used_g = set(), set()
            if sub.size:
                for flat in np.argsort(-sub, axis=None):
                    i, j = np.unravel_index(flat, sub.shape)
                    if sub[i, j] < iou_threshold:
                        break
                    if i not in used_p and j not in used_g:
                        used_p.add(i)
                        used_g.add(j)
            tp += len(used_g)
            fn += num_gts - len(used_g)
            fp += sum(1 for i, q in enumerate(idx) if i not in used_p and not ignored[q])
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        results.append({"precision": precision, "recall": recall, "f1": f1,
                        "tp": tp, "fp": fp, "fn": fn, "threshold": float(thr)})
    return results


DEFAULT_THRESHOLDS = [round(float(t), 2) for t in np.arange(0.10, 0.71, 0.05)]


@torch.no_grad()
def sweep_confidence_thresholds(
    model: nn.Module,
    loader: Any,
    device: torch.device,
    thresholds: Optional[List[float]] = None,
    iou_threshold: float = 0.5,
) -> Dict[str, Any]:
    """Runs inference once and sweeps the confidence threshold."""
    thresholds = thresholds or DEFAULT_THRESHOLDS
    cached = _collect_predictions(model, loader, device, min(thresholds))
    results = _sweep(cached, thresholds, iou_threshold)
    return {"best": max(results, key=lambda r: r["f1"]), "all": results}


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    loader: Any,
    device: torch.device,
    conf_thresh: Optional[float] = None,
    iou_thresh: float = 0.5,
    render_size: int = 256,
) -> Dict[str, float]:
    """
    Instance P/R/F1 and the paper's pixel-area metric in one inference pass.
    With conf_thresh=None the best-F1 threshold is chosen (use this on validation,
    then pass that value explicitly for the test split).
    """
    thresholds = DEFAULT_THRESHOLDS if conf_thresh is None else [conf_thresh]
    cached = _collect_predictions(model, loader, device, min(thresholds))
    best = max(_sweep(cached, thresholds, iou_thresh), key=lambda r: r["f1"])

    inter, pred_area, gt_area = 0.0, 0.0, 0.0
    for scores, polys, gts, ignores in cached:
        pm, gm, im = (np.zeros((render_size, render_size), np.uint8) for _ in range(3))
        for canvas, items in ((pm, polys[scores > best["threshold"]]), (gm, gts), (im, ignores)):
            for poly in items:
                cv2.fillPoly(canvas, [(poly * render_size).astype(np.int32)], 1)
        pm = pm & (1 - (im & (1 - gm)))
        inter += float((pm & gm).sum())
        pred_area += float(pm.sum())
        gt_area += float(gm.sum())

    P = inter / (pred_area + 1e-9)
    R = inter / (gt_area + 1e-9)
    F = 2 * P * R / (P + R + 1e-9) if (P + R) > 0 else 0.0

    return {**best, "area_precision": float(P), "area_recall": float(R), "area_f1": float(F)}
