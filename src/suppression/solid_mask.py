import numpy as np


def solid_boxes(image: np.ndarray, boxes: list[list[float]], color: tuple[int, int, int] = (128, 128, 128)) -> np.ndarray:
    out = image.copy()
    for x1, y1, x2, y2 in boxes:
        out[int(y1):int(y2), int(x1):int(x2)] = color
    return out


def solid_masks(image: np.ndarray, masks: list[np.ndarray], color: tuple[int, int, int] = (128, 128, 128)) -> np.ndarray:
    out = image.copy()
    for mask in masks:
        out[mask] = color
    return out
