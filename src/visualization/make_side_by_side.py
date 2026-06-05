import numpy as np
import cv2

from src.visualization.draw_boxes import draw_boxes


def make_side_by_side(
    original: np.ndarray,
    result,                  # PipelineResult
    draw_detections: bool = True,
) -> np.ndarray:
    left = original.copy()
    if draw_detections and result.boxes:
        left = draw_boxes(left, result.boxes)

    right = result.suppressed

    
    h = max(left.shape[0], right.shape[0])
    def pad(img):
        if img.shape[0] < h:
            pad = np.zeros((h - img.shape[0], img.shape[1], 3), dtype=np.uint8)
            return np.vstack([img, pad])
        return img

    return np.hstack([pad(left), pad(right)])
