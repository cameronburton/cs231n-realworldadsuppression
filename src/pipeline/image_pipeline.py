from dataclasses import dataclass, field

import numpy as np
from src.evaluation.latency import LatencyProfiler
from src.utils.config import load_config
from src.utils.logging import get_logger

log = get_logger(__name__)


@dataclass
class PipelineResult:
    boxes: list[dict]
    masks: list[np.ndarray]
    suppressed: np.ndarray
    timings: dict = field(default_factory=dict)
    qwen_proposals: list[dict] = field(default_factory=list)
    qwen_raw_response: str = ""
    qwen_diagnostics: dict = field(default_factory=dict)
    used_full_image_fallback: bool = False


class ImagePipeline:
    def __init__(self, cfg_path: str = "configs/pipeline.yaml"):
        cfg = load_config(cfg_path)
        self.cfg = cfg
        self.profiler = LatencyProfiler()
        self.proposer = self._build_proposer(cfg)
        self.segmenter = self._build_segmenter(cfg)
        self.suppress_fn = self._build_suppressor(cfg)

    def _build_proposer(self, cfg):
        if cfg.proposer == "yolo":
            from src.models.yolo_detector import YOLODetector
            return YOLODetector(cfg_path=cfg.yolo_cfg)
        if cfg.proposer == "qwen":
            from src.models.qwen_proposer import QwenProposer
            return QwenProposer(cfg_path=cfg.qwen_cfg)
        if cfg.proposer == "qwen_yolo":
            from src.models.qwen_yolo_proposer import QwenYOLOProposer

            return QwenYOLOProposer(
                qwen_cfg_path=cfg.qwen_cfg,
                yolo_cfg_path=cfg.yolo_cfg,
                hybrid_cfg_path=cfg.qwen_yolo_cfg,
            )
        raise ValueError(f"Unknown proposer: {cfg.proposer}")

    def _build_segmenter(self, cfg):
        if cfg.segmenter == "none":
            return None
        if cfg.segmenter == "sam":
            from src.models.sam_segmenter import SAMSegmenter

            return SAMSegmenter(cfg_path=cfg.sam_cfg)
        raise ValueError(f"Unknown segmenter: {cfg.segmenter}")

    def _build_suppressor(self, cfg):
        method = cfg.suppression
        if method == "blur":
            from src.suppression.blur import blur_boxes, blur_masks

            return blur_masks if cfg.segmenter != "none" else blur_boxes
        if method == "pixelate":
            from src.suppression.pixelate import pixelate_boxes, pixelate_masks

            return pixelate_masks if cfg.segmenter != "none" else pixelate_boxes
        if method == "solid":
            from src.suppression.solid_mask import solid_boxes, solid_masks

            return solid_masks if cfg.segmenter != "none" else solid_boxes
        if method == "texture":
            from src.suppression.neutral_texture import texture_boxes, texture_masks

            return texture_masks if cfg.segmenter != "none" else texture_boxes
        raise ValueError(f"Unknown suppression: {method}")

    def run(self, image: np.ndarray) -> PipelineResult:
        with self.profiler.measure("proposal"):
            dets = self.proposer.predict(image)

        boxes = [d["box"] for d in dets]
        masks = []

        if self.segmenter is not None and boxes:
            with self.profiler.measure("segmentation"):
                masks = self.segmenter.predict(image, boxes)

        with self.profiler.measure("suppression"):
            if masks:
                suppressed = self.suppress_fn(image, masks)
            elif boxes:
                suppressed = self.suppress_fn(image, boxes)
            else:
                suppressed = image.copy()

        timings = self.profiler.summary()
        timings.update(getattr(self.proposer, "last_timings", {}))
        return PipelineResult(
            boxes=dets,
            masks=masks,
            suppressed=suppressed,
            timings=timings,
            qwen_proposals=getattr(self.proposer, "last_qwen_proposals", []),
            qwen_raw_response=getattr(self.proposer, "last_qwen_raw_response", ""),
            qwen_diagnostics=getattr(self.proposer, "last_qwen_diagnostics", {}),
            used_full_image_fallback=getattr(self.proposer, "last_used_full_image_fallback", False),
        )
