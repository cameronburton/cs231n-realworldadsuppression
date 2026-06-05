import json
import re
from typing import Any

from src.utils.logging import get_logger


log = get_logger(__name__)


def parse_qwen_response_with_diagnostics(raw: str) -> tuple[list[dict], dict]:
    """Extract candidates and report which fallback recovered the response."""
    parsed: Any = None
    parse_mode = "none"
    try:
        parsed = json.loads(raw.strip())
        parse_mode = "clean_json"
    except (TypeError, json.JSONDecodeError):
        match = re.search(r"\[.*\]", raw or "", re.DOTALL)
        if match:
            try:
                parsed = json.loads(match.group())
                parse_mode = "embedded_json_array"
            except json.JSONDecodeError:
                parsed = None

    if isinstance(parsed, dict):
        ads = parsed.get("ads", [])
        candidates = ads if isinstance(ads, list) else []
        return candidates, {"parse_mode": parse_mode, "raw_candidate_count": len(candidates)}
    if isinstance(parsed, list) and all(isinstance(item, dict) for item in parsed):
        return parsed, {"parse_mode": parse_mode, "raw_candidate_count": len(parsed)}

    boxes = re.findall(
        r"\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,"
        r"\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]",
        raw or "",
    )
    candidates = [{"box": [float(v) for v in box]} for box in boxes]
    if candidates:
        parse_mode = "bare_box_regex"
    return candidates, {"parse_mode": parse_mode, "raw_candidate_count": len(candidates)}


def parse_qwen_response(raw: str) -> list[dict]:
    return parse_qwen_response_with_diagnostics(raw)[0]


def normalize_qwen_candidates(
    candidates: list[dict],
    original_size: tuple[int, int],
    processed_size: tuple[int, int],
    min_box_area: float,
) -> list[dict]:
    return normalize_qwen_candidates_with_diagnostics(
        candidates, original_size, processed_size, min_box_area
    )[0]


def normalize_qwen_candidates_with_diagnostics(
    candidates: list[dict],
    original_size: tuple[int, int],
    processed_size: tuple[int, int],
    min_box_area: float,
) -> tuple[list[dict], dict]:
    """Map resized-image coordinates back to the original image and validate."""
    img_h, img_w = original_size
    processed_h, processed_w = processed_size
    if processed_h <= 0 or processed_w <= 0:
        raise ValueError("Processed image dimensions must be positive")

    sx, sy = img_w / processed_w, img_h / processed_h
    dets = []
    rejected = {
        "not_an_object": 0,
        "malformed_box": 0,
        "non_numeric_box": 0,
        "too_small": 0,
    }
    for candidate in candidates:
        if not isinstance(candidate, dict):
            rejected["not_an_object"] += 1
            continue
        box = candidate.get("bbox", candidate.get("bbox_2d", candidate.get("box", [])))
        if not isinstance(box, (list, tuple)) or len(box) != 4:
            rejected["malformed_box"] += 1
            continue
        try:
            x1, y1, x2, y2 = [float(v) for v in box]
        except (TypeError, ValueError):
            rejected["non_numeric_box"] += 1
            continue
        x1, x2 = sorted((max(0.0, min(x1 * sx, img_w)), max(0.0, min(x2 * sx, img_w))))
        y1, y2 = sorted((max(0.0, min(y1 * sy, img_h)), max(0.0, min(y2 * sy, img_h))))
        if (x2 - x1) * (y2 - y1) < min_box_area:
            rejected["too_small"] += 1
            continue
        try:
            confidence = float(candidate.get("confidence", candidate.get("conf", 1.0)))
        except (TypeError, ValueError):
            confidence = 1.0
        dets.append({
            "box": [x1, y1, x2, y2],
            "conf": confidence,
            "class_id": 0,
            "description": candidate.get("description", candidate.get("reason", candidate.get("label", ""))),
        })
    return dets, {"valid_proposal_count": len(dets), "rejected": rejected}


class QwenProposer:
    def __init__(self, cfg_path: str = "configs/qwen.yaml"):
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        from src.utils.config import load_config

        cfg = load_config(cfg_path)
        self.cfg = cfg
        dtype = getattr(torch, str(cfg.torch_dtype))
        self.processor = AutoProcessor.from_pretrained(
            cfg.model_id,
            min_pixels=cfg.min_pixels,
            max_pixels=cfg.max_pixels,
            use_fast=True,
        )
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            cfg.model_id,
            torch_dtype=dtype,
            device_map=cfg.device,
        )
        self.model.eval()
        log.info("Qwen proposer loaded on %s", cfg.device)

    def predict(self, image) -> list[dict]:
        from PIL import Image
        import torch
        from qwen_vl_utils import process_vision_info

        messages = [
            {"role": "system", "content": self.cfg.system_prompt},
            {"role": "user", "content": [
                {"type": "image", "image": Image.fromarray(image)},
                {"type": "text", "text": "Identify all advertisement and promotional display regions. Return JSON only."},
            ]},
        ]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self.processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            return_tensors="pt",
        ).to(self.cfg.device)
        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.cfg.max_new_tokens,
                do_sample=False,
            )
        generated = output_ids[0][inputs["input_ids"].shape[1]:]
        raw = self.processor.decode(generated, skip_special_tokens=True)

        # Qwen2.5-VL emits absolute coordinates in processor-resized image space.
        grid = inputs["image_grid_thw"][0]
        processed_h, processed_w = int(grid[1]) * 14, int(grid[2]) * 14
        candidates, parse_diagnostics = parse_qwen_response_with_diagnostics(raw)
        proposals, validation_diagnostics = normalize_qwen_candidates_with_diagnostics(
            candidates,
            original_size=image.shape[:2],
            processed_size=(processed_h, processed_w),
            min_box_area=self.cfg.min_box_area,
        )
        self.last_raw_response = raw
        self.last_diagnostics = {**parse_diagnostics, **validation_diagnostics}
        return proposals
