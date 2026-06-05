import cv2
import numpy as np


def draw_boxes(
    image: np.ndarray,
    detections: list[dict] | list[list],
    color: tuple[int, int, int] = (255, 80, 0),
    thickness: int = 2,
    show_conf: bool = True,
) -> np.ndarray:
    out = image.copy()
    for det in detections:
        # accept both {box, conf} dicts and raw [x1,y1,x2,y2] lists
        if isinstance(det, dict):
            x1, y1, x2, y2 = [int(v) for v in det["box"]]
            conf = det.get("conf")
        else:
            x1, y1, x2, y2 = [int(v) for v in det]
            conf = None
        cv2.rectangle(out, (x1, y1), (x2, y2), color, thickness)
        if show_conf and conf is not None:
            label = f"{conf:.2f}"
            cv2.putText(out, label, (x1, max(y1 - 6, 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    return out
