import numpy as np


def mask_iou(pred_mask: np.ndarray, gt_mask: np.ndarray):
    intersection = (pred_mask & gt_mask).sum()
    union = (pred_mask | gt_mask).sum()
    return float(intersection / union) if union > 0 else 0.0


def false_suppression_area(masks: list[np.ndarray], gt_ad_mask: np.ndarray):
    if not masks:
        return 0.0
    combined = np.zeros_like(gt_ad_mask, dtype=bool)
    for m in masks:
        combined |= m
    suppressed = combined.sum()
    if suppressed == 0:
        return 0.0
    return float((combined & ~gt_ad_mask).sum() / suppressed)


def mean_mask_iou(pred_masks: list[np.ndarray], gt_masks: list[np.ndarray]):
    if not pred_masks:
        return 0.0
    return float(np.mean([mask_iou(p, g) for p, g in zip(pred_masks, gt_masks)]))
