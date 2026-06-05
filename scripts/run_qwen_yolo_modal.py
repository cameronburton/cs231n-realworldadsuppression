import modal


app = modal.App("cs231n-qwen-yolo")

image = (
    modal.Image.from_registry(
        "pytorch/pytorch:2.4.1-cuda12.1-cudnn9-devel",
        add_python="3.11",
    )
    .apt_install("git", "wget")
    .pip_install(
        "transformers>=4.49,<4.52",
        "accelerate>=0.27",
        "qwen-vl-utils==0.0.14",
        "ultralytics>=8.2",
        "Pillow>=10.0",
        "tqdm>=4.66",
        "hydra-core>=1.3.2",
        "iopath>=0.1.9",
    )
    .run_commands(
        "pip uninstall -y opencv-python || true",
        "pip install opencv-python-headless",
        "pip install git+https://github.com/facebookresearch/segment-anything-2.git --no-deps --no-build-isolation",
        "mkdir -p /checkpoints",
        "wget -q -O /checkpoints/sam2_hiera_small.pt https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_small.pt",
    )
)

data_vol = modal.Volume.from_name("cs231n-data", create_if_missing=False)
hf_cache_vol = modal.Volume.from_name("cs231n-hf-cache", create_if_missing=True)
yolo_vol = modal.Volume.from_name("cs231n-yolo-outputs", create_if_missing=False)


@app.function(
    image=image,
    gpu="A10G",
    timeout=7200,
    retries=2,
    volumes={
        "/data": data_vol,
        "/root/.cache/huggingface": hf_cache_vol,
        "/yolo_outputs": yolo_vol,
    },
)
def run_qwen_yolo(
    records: list,
    split: str = "test",
    use_sam: bool = False,
    crop_padding_ratio: float = 1.0,
    yolo_weights_path: str = "/yolo_outputs/yolo/ad_detector/weights/last.pt",
) -> list:
    import json
    import re
    import time

    import cv2
    import numpy as np
    import torch
    from PIL import Image
    from qwen_vl_utils import process_vision_info
    from tqdm import tqdm
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration as QwenVL
    from ultralytics import YOLO

    system_prompt = (
        "Identify all possible advertisement or promotional display regions in this image.\n\n"
        "Include: billboards, posters, wall ads, digital ad screens, product advertisements, "
        "movie/show posters, branded promotional panels, banners, ads on bus shelters, subway walls, "
        "kiosks, and storefront windows. Return uncertain candidates too if they may be advertisements.\n\n"
        "Do not include: traffic signs, subway maps, safety signs, train arrival boards, restaurant menus, "
        "purely navigational signs.\n\n"
        "Return JSON only:\n"
        '[{"label": "advertisement", "bbox": [x1, y1, x2, y2], "confidence": 0.0-1.0, "reason": "short reason"}]'
    )
    min_pixels, max_pixels = 256 * 28 * 28, 1280 * 28 * 28
    processor = AutoProcessor.from_pretrained(
        "Qwen/Qwen2.5-VL-7B-Instruct",
        min_pixels=min_pixels,
        max_pixels=max_pixels,
        use_fast=True,
    )
    qwen = QwenVL.from_pretrained(
        "Qwen/Qwen2.5-VL-7B-Instruct",
        torch_dtype=torch.bfloat16,
        device_map="cuda",
    )
    qwen.eval()
    yolo = YOLO(yolo_weights_path)

    sam_predictor = None
    if use_sam:
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor
        sam_model = build_sam2("sam2_hiera_s.yaml", "/checkpoints/sam2_hiera_small.pt", device="cuda")
        sam_predictor = SAM2ImagePredictor(sam_model)

    def parse_candidates(raw):
        parsed = None
        parse_mode = "none"
        try:
            parsed = json.loads(raw.strip())
            parse_mode = "clean_json"
        except Exception:
            match = re.search(r"\[.*\]", raw, re.DOTALL)
            if match:
                try:
                    parsed = json.loads(match.group())
                    parse_mode = "embedded_json_array"
                except Exception:
                    pass
        if isinstance(parsed, dict):
            candidates = parsed.get("ads", [])
            candidates = candidates if isinstance(candidates, list) else []
            return candidates, {"parse_mode": parse_mode, "raw_candidate_count": len(candidates)}
        if isinstance(parsed, list) and all(isinstance(item, dict) for item in parsed):
            return parsed, {"parse_mode": parse_mode, "raw_candidate_count": len(parsed)}

        boxes = re.findall(
            r"\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,"
            r"\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]",
            raw or "",
        )
        candidates = [{"bbox": [float(v) for v in box], "confidence": 1.0} for box in boxes]
        if candidates:
            parse_mode = "bare_box_regex"
        return candidates, {"parse_mode": parse_mode, "raw_candidate_count": len(candidates)}

    def qwen_predict(img_rgb):
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": [
                {"type": "image", "image": Image.fromarray(img_rgb)},
                {"type": "text", "text": "Identify all advertisement and promotional display regions. Return JSON only."},
            ]},
        ]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = processor(text=[text], images=image_inputs, videos=video_inputs, return_tensors="pt").to("cuda")
        with torch.no_grad():
            output_ids = qwen.generate(**inputs, max_new_tokens=512, do_sample=False)
        generated = output_ids[0][inputs["input_ids"].shape[1]:]
        raw = processor.decode(generated, skip_special_tokens=True)
        grid = inputs["image_grid_thw"][0]
        resized_h, resized_w = int(grid[1]) * 14, int(grid[2]) * 14
        img_h, img_w = img_rgb.shape[:2]
        sx, sy = img_w / resized_w, img_h / resized_h
        candidates, diagnostics = parse_candidates(raw)
        rejected = {
            "not_an_object": 0,
            "malformed_box": 0,
            "non_numeric_box": 0,
            "too_small": 0,
        }
        dets = []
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
            if (x2 - x1) * (y2 - y1) < 500:
                rejected["too_small"] += 1
                continue
            try:
                confidence = float(candidate.get("confidence", candidate.get("conf", 1.0)))
            except (TypeError, ValueError):
                confidence = 1.0
            dets.append({"box": [x1, y1, x2, y2], "conf": confidence, "class_id": 0})
        diagnostics.update({"valid_proposal_count": len(dets), "rejected": rejected})
        return dets, raw, diagnostics

    def yolo_predict(img_rgb):
        out = yolo(img_rgb, conf=0.25, iou=0.45, verbose=False)[0]
        if out.boxes is None or len(out.boxes) == 0:
            return []
        return [
            {"box": box.tolist(), "conf": float(conf), "class_id": int(cls)}
            for box, conf, cls in zip(
                out.boxes.xyxy.cpu().numpy(),
                out.boxes.conf.cpu().numpy(),
                out.boxes.cls.cpu().numpy(),
            )
        ]

    def iou(left, right):
        x1, y1 = max(left[0], right[0]), max(left[1], right[1])
        x2, y2 = min(left[2], right[2]), min(left[3], right[3])
        intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        left_area = max(0.0, left[2] - left[0]) * max(0.0, left[3] - left[1])
        right_area = max(0.0, right[2] - right[0]) * max(0.0, right[3] - right[1])
        union = left_area + right_area - intersection
        return intersection / union if union else 0.0

    def nms(dets):
        pending = sorted(dets, key=lambda det: det["conf"], reverse=True)
        kept = []
        while pending:
            best = pending.pop(0)
            kept.append(best)
            pending = [det for det in pending if iou(best["box"], det["box"]) <= 0.45]
        return kept

    predictions = []
    for record in tqdm(records, desc="qwen+yolo"):
        img_bgr = cv2.imread(f"/data/yolo_dataset/images/{split}/{record['image_id']}.jpg")
        if img_bgr is None:
            continue
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        img_h, img_w = img_rgb.shape[:2]

        started = time.perf_counter()
        proposals, qwen_raw_response, qwen_diagnostics = qwen_predict(img_rgb)
        qwen_ms = (time.perf_counter() - started) * 1000

        started = time.perf_counter()
        refined = []
        for proposal in proposals:
            x1, y1, x2, y2 = proposal["box"]
            pad_x, pad_y = (x2 - x1) * crop_padding_ratio, (y2 - y1) * crop_padding_ratio
            cx1, cy1 = int(max(0.0, x1 - pad_x)), int(max(0.0, y1 - pad_y))
            cx2, cy2 = int(min(img_w, x2 + pad_x)), int(min(img_h, y2 + pad_y))
            if cx2 <= cx1 or cy2 <= cy1:
                continue
            for det in yolo_predict(img_rgb[cy1:cy2, cx1:cx2]):
                bx1, by1, bx2, by2 = det["box"]
                refined.append({**det, "box": [bx1 + cx1, by1 + cy1, bx2 + cx1, by2 + cy1]})
        refinement_ms = (time.perf_counter() - started) * 1000

        used_fallback = not refined
        fallback_ms = 0.0
        if used_fallback:
            started = time.perf_counter()
            refined = yolo_predict(img_rgb)
            fallback_ms = (time.perf_counter() - started) * 1000
        refined = nms(refined)

        segmentation_ms = 0.0
        if sam_predictor and refined:
            started = time.perf_counter()
            sam_predictor.set_image(img_rgb)
            for det in refined:
                sam_predictor.predict(box=np.array(det["box"], dtype=np.float32), multimask_output=False)
            segmentation_ms = (time.perf_counter() - started) * 1000

        predictions.append({
            "image_id": record["image_id"],
            "predictions": refined,
            "qwen_proposals": proposals,
            "qwen_raw_response": qwen_raw_response,
            "qwen_diagnostics": qwen_diagnostics,
            "crop_refinement_count": len(refined) if not used_fallback else 0,
            "used_full_image_fallback": used_fallback,
            "timings": {
                "qwen_proposal": {"mean_ms": qwen_ms},
                "yolo_refinement": {"mean_ms": refinement_ms},
                "fallback_yolo": {"mean_ms": fallback_ms},
                "segmentation": {"mean_ms": segmentation_ms},
                "suppression": {"mean_ms": 0.0},
            },
        })
    return predictions


@app.local_entrypoint()
def main(
    split: str = "test",
    max_images: int = 0,
    segmenter: str = "none",
    shards: int = 20,
    crop_padding_ratio: float = 1.0,
    yolo_weights_path: str = "/yolo_outputs/yolo/ad_detector/weights/last.pt",
):
    import json
    from pathlib import Path

    with open(f"data/splits/{split}.json") as f:
        records = json.load(f)
    if max_images > 0:
        records = records[:max_images]

    use_sam = segmenter == "sam"
    exp_name = f"qwen_yolo_{'sam' if use_sam else 'none'}_blur"
    n = max(1, min(shards, len(records)))
    record_shards = [records[i::n] for i in range(n)]
    out_dir = Path(f"outputs/{exp_name}")
    out_dir.mkdir(parents=True, exist_ok=True)

    predictions, failed = [], 0
    for result in run_qwen_yolo.map(
        record_shards,
        kwargs={
            "split": split,
            "use_sam": use_sam,
            "crop_padding_ratio": crop_padding_ratio,
            "yolo_weights_path": yolo_weights_path,
        },
        return_exceptions=True,
    ):
        if isinstance(result, Exception):
            failed += 1
            print(f"  a shard failed: {result!r}")
            continue
        predictions.extend(result)
        with open(out_dir / "predictions.json", "w") as f:
            json.dump(predictions, f)

    print(
        f"Done: {len(predictions)} predictions saved to {out_dir}/predictions.json"
        + (f" ({failed} shard(s) failed)" if failed else "")
    )
