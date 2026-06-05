import numpy as np

def draw_masks(
    image: np.ndarray,
    masks: list[np.ndarray],
    color: tuple[int, int, int] = (255, 80, 0),
    alpha: float = 0.4,
) -> np.ndarray:
    out = image.copy().astype(np.float32)
    overlay = image.copy().astype(np.float32)
    for mask in masks:
        overlay[mask] = color
    return np.clip((1 - alpha) * out + alpha * overlay, 0, 255).astype(np.uint8)
