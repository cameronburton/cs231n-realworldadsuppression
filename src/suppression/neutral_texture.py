import numpy as np


def texture_boxes(image: np.ndarray, boxes: list[list[float]], seed: int = 0) -> np.ndarray:
    out = image.copy()
    rng = np.random.default_rng(seed)
    for x1, y1, x2, y2 in boxes:
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
        h, w = y2 - y1, x2 - x1
        if h <= 0 or w <= 0:
            continue
        noise = rng.integers(100, 156, size=(h, w, 3), dtype=np.uint8)
        out[y1:y2, x1:x2] = noise
    return out


def texture_masks(image: np.ndarray, masks: list[np.ndarray], seed: int = 0) -> np.ndarray:
    out = image.copy()
    rng = np.random.default_rng(seed)
    noise = rng.integers(100, 156, size=image.shape, dtype=np.uint8)
    for mask in masks:
        out[mask] = noise[mask]
    return out
