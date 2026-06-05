import time

from src.models.qwen_proposer import QwenProposer
from src.models.yolo_detector import YOLODetector


def pad_box(box: list[float], image_width: int, image_height: int, padding_ratio: float) -> list[float]:
    x1, y1, x2, y2 = box
    pad_x = (x2 - x1) * padding_ratio
    pad_y = (y2 - y1) * padding_ratio
    return [
        max(0.0, x1 - pad_x),
        max(0.0, y1 - pad_y),
        min(float(image_width), x2 + pad_x),
        min(float(image_height), y2 + pad_y),
    ]


def translate_detection(detection: dict, offset_x: float, offset_y: float) -> dict:
    x1, y1, x2, y2 = detection["box"]
    return {
        **detection,
        "box": [x1 + offset_x, y1 + offset_y, x2 + offset_x, y2 + offset_y],
    }


def box_iou(left: list[float], right: list[float]) -> float:
    x1, y1 = max(left[0], right[0]), max(left[1], right[1])
    x2, y2 = min(left[2], right[2]), min(left[3], right[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    left_area = max(0.0, left[2] - left[0]) * max(0.0, left[3] - left[1])
    right_area = max(0.0, right[2] - right[0]) * max(0.0, right[3] - right[1])
    union = left_area + right_area - intersection
    return intersection / union if union else 0.0


def non_max_suppression(detections: list[dict], iou_threshold: float) -> list[dict]:
    pending = sorted(detections, key=lambda det: det["conf"], reverse=True)
    kept = []
    while pending:
        best = pending.pop(0)
        kept.append(best)
        pending = [det for det in pending if box_iou(best["box"], det["box"]) <= iou_threshold]
    return kept


class QwenYOLOProposer:
    def __init__(
        self,
        qwen_cfg_path: str = "configs/qwen.yaml",
        yolo_cfg_path: str = "configs/yolo.yaml",
        hybrid_cfg_path: str = "configs/qwen_yolo.yaml",
        qwen=None,
        yolo=None,
        cfg=None,
    ):
        if cfg is None:
            from src.utils.config import load_config
            cfg = load_config(hybrid_cfg_path)
        self.padding_ratio = float(cfg.crop_padding_ratio)
        self.fallback_to_full_image = bool(cfg.fallback_to_full_image)
        self.nms_iou_threshold = float(cfg.nms_iou_threshold)
        self.qwen = qwen or QwenProposer(cfg_path=qwen_cfg_path)
        self.yolo = yolo or YOLODetector(cfg_path=yolo_cfg_path)
        self.last_qwen_proposals = []
        self.last_qwen_raw_response = ""
        self.last_qwen_diagnostics = {}
        self.last_used_full_image_fallback = False
        self.last_timings = {}

    def predict(self, image) -> list[dict]:
        started = time.perf_counter()
        proposals = self.qwen.predict(image)
        qwen_ms = (time.perf_counter() - started) * 1000

        image_h, image_w = image.shape[:2]
        refined = []
        started = time.perf_counter()
        for proposal in proposals:
            crop_box = pad_box(proposal["box"], image_w, image_h, self.padding_ratio)
            x1, y1, x2, y2 = [int(v) for v in crop_box]
            if x2 <= x1 or y2 <= y1:
                continue
            crop = image[y1:y2, x1:x2]
            refined.extend(translate_detection(det, x1, y1) for det in self.yolo.predict(crop))
        refinement_ms = (time.perf_counter() - started) * 1000

        used_fallback = self.fallback_to_full_image and not refined
        fallback_ms = 0.0
        if used_fallback:
            started = time.perf_counter()
            refined = self.yolo.predict(image)
            fallback_ms = (time.perf_counter() - started) * 1000

        self.last_qwen_proposals = proposals
        self.last_qwen_raw_response = getattr(self.qwen, "last_raw_response", "")
        self.last_qwen_diagnostics = getattr(self.qwen, "last_diagnostics", {})
        self.last_used_full_image_fallback = used_fallback
        self.last_timings = {
            "qwen_proposal": {"mean_ms": qwen_ms},
            "yolo_refinement": {"mean_ms": refinement_ms},
            "fallback_yolo": {"mean_ms": fallback_ms},
        }
        return non_max_suppression(refined, self.nms_iou_threshold)
