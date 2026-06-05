import numpy as np

from src.utils.config import load_config
from src.utils.logging import get_logger

log = get_logger(__name__)


class SAMSegmenter:
    def __init__(self, cfg_path: str = "configs/sam.yaml"):
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        cfg = load_config(cfg_path)
        self.cfg = cfg
        self.device = cfg.device
        self.box_padding = cfg.box_padding_px

        sam2_model = build_sam2(cfg.model_cfg, cfg.checkpoint, device=cfg.device)
        self.predictor = SAM2ImagePredictor(sam2_model)
        log.info(f"SAM2 loaded on {cfg.device}")

    def predict(self, image: np.ndarray, boxes: list[list[float]]) -> list[np.ndarray]:
        """
        image:  H×W×3 numpy array (RGB)
        boxes:  list of [x1, y1, x2, y2] absolute pixels
        returns list of bool H×W masks, one per box
        """
        if not boxes:
            return []

        import torch
        self.predictor.set_image(image)

        padded = self._pad_boxes(boxes, image.shape[1], image.shape[0])
        boxes_tensor = torch.tensor(padded, dtype=torch.float32).to(self.device)

        masks_out = []
        for box in boxes_tensor:
            masks, scores, _ = self.predictor.predict(
                box=box.cpu().numpy(),
                multimask_output=self.cfg.multimask_output,
            )
            # masks shape: [N, H, W] — take the best scoring one
            best = masks[np.argmax(scores)]
            masks_out.append(best.astype(bool))

        return masks_out

    def _pad_boxes(
        self, boxes: list[list[float]], img_w: int, img_h: int
    ) -> list[list[float]]:
        p = self.box_padding
        padded = []
        for x1, y1, x2, y2 in boxes:
            padded.append([
                max(0, x1 - p),
                max(0, y1 - p),
                min(img_w, x2 + p),
                min(img_h, y2 + p),
            ])
        return padded
