from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from src.utils.logging import get_logger

if TYPE_CHECKING:
    import numpy as np

log = get_logger(__name__)

class YOLODetector:
    def __init__(self, cfg_path: str = "configs/yolo.yaml", weights: str | None = None):
        from ultralytics import YOLO
        from src.utils.config import load_config

        cfg = load_config(cfg_path)
        self.cfg = cfg
        model_path = weights or cfg.model
        self.model = YOLO(model_path)
        self.conf_threshold = cfg.conf_threshold
        self.iou_threshold = cfg.iou_threshold

    def train(self):
        log.info("Starting YOLO training...")
        self.model.train(
            data=self.cfg.data,
            epochs=self.cfg.epochs,
            imgsz=self.cfg.imgsz,
            batch=self.cfg.batch,
            device=self.cfg.device,
            workers=self.cfg.workers,
            patience=self.cfg.patience,
            project=self.cfg.project,
            name=self.cfg.name,
            save_period=self.cfg.save_period,
        )
        log.info("Done")

    def predict(self, image: np.ndarray):
        results = self.model(
            image,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            verbose=False,
            )
        return self._parse_results(results[0])
    
    def predict_batch(self, images:list[np.ndarray]):
        results = self.model(
            images,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            verbose=False,
        )
        return [self._parse_results(r) for r in results]
    
    def _parse_results(self, result) -> list[dict]:
        dets = []
        if result.boxes is None or len(result.boxes) == 0:
            return dets
        boxes = result.boxes.xyxy.cpu().numpy()   # [N, 4] x1y1x2y2
        confs = result.boxes.conf.cpu().numpy()   # [N]
        classes = result.boxes.cls.cpu().numpy()  # [N]
        for box, conf, cls in zip(boxes, confs, classes):
            dets.append({
                "box": box.tolist(),        # [x1, y1, x2, y2] absolute pixels
                "conf": float(conf),
                "class_id": int(cls),
            })
        return dets
