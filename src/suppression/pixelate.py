import cv2
import numpy as np


def pixelate_boxes(image: np.ndarray, boxes: list[list[float]], block_size: int = 16) -> np.ndarray:
    out = image.copy()
    for x1, y1, x2, y2 in boxes:
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
        region = out[y1:y2, x1:x2]
        if region.size == 0:
            continue
        h, w = region.shape[:2]
        small = cv2.resize(region, (max(1, w // block_size), max(1, h // block_size)), interpolation=cv2.INTER_LINEAR)
        out[y1:y2, x1:x2] = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
    return out


def pixelate_masks(image: np.ndarray, masks: list[np.ndarray], block_size: int = 16) -> np.ndarray:
    out = image.copy()
    h, w = image.shape[:2]
    small = cv2.resize(image, (max(1, w // block_size), max(1, h // block_size)), interpolation=cv2.INTER_LINEAR)
    pixelated = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
    for mask in masks:
        out[mask] = pixelated[mask]
    return out
