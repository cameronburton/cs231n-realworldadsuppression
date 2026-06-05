import cv2
import numpy as np


def _ensure_odd(k: int) -> int:
    return k if k % 2 == 1 else k + 1


def blur_boxes(image: np.ndarray, boxes: list[list[float]], ksize: int = 51) -> np.ndarray:
    out = image.copy()
    k = _ensure_odd(ksize)
    for x1, y1, x2, y2 in boxes:
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
        region = out[y1:y2, x1:x2]
        if region.size == 0:
            continue
        out[y1:y2, x1:x2] = cv2.GaussianBlur(region, (k, k), 0)
    return out


def blur_masks(image: np.ndarray, masks: list[np.ndarray], ksize: int = 51) -> np.ndarray:
    out = image.copy()
    k = _ensure_odd(ksize)
    blurred = cv2.GaussianBlur(image, (k, k), 0)
    for mask in masks:
        out[mask] = blurred[mask]
    return out
