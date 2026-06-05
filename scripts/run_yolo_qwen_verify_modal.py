import modal


app = modal.App("cs231n-yolo-qwen-verify")

image = (
    modal.Image.from_registry(
        "pytorch/pytorch:2.4.1-cuda12.1-cudnn9-devel",
        add_python="3.11",
    )
    .apt_install("git", "wget", "libgl1", "libglib2.0-0")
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
        "pip install 'numpy<2.0' --force-reinstall",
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
def run_yolo_qwen_verify(
    records: list,
    split: str = "test",
    yolo_conf_threshold: float = 0.10,
    auto_keep_threshold: float = 0.40,
    yolo_weights_path: str = "/yolo_outputs/yolo/ad_detector_yolov8s_1280_long/weights/best.pt",
    segmenter: str = "none",
    demo_image_ids: list[str] | None = None,
) -> dict:
    import json
    import re
    import time

    import cv2
    import numpy as np
    import torch
    from PIL import Image, ImageDraw, ImageOps
    from qwen_vl_utils import process_vision_info
    from tqdm import tqdm
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration as QwenVL
    from ultralytics import YOLO

    processor = AutoProcessor.from_pretrained(
        "Qwen/Qwen2.5-VL-7B-Instruct",
        min_pixels=256 * 28 * 28,
        max_pixels=1280 * 28 * 28,
        use_fast=True,
    )
    qwen = QwenVL.from_pretrained(
        "Qwen/Qwen2.5-VL-7B-Instruct",
        torch_dtype=torch.bfloat16,
        device_map="cuda",
    )
    qwen.eval()
    yolo = YOLO(yolo_weights_path)
    predictor = None
    if segmenter == "sam":
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        sam_model = build_sam2("sam2_hiera_s.yaml", "/checkpoints/sam2_hiera_small.pt", device="cuda")
        predictor = SAM2ImagePredictor(sam_model)
    elif segmenter != "none":
        raise ValueError(f"Unknown segmenter: {segmenter}")
    demo_image_ids = set(demo_image_ids or [])

    def yolo_predict(img_rgb):
        out = yolo(img_rgb, conf=yolo_conf_threshold, iou=0.45, verbose=False)[0]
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

    def make_contact_sheet(img_rgb, candidates):
        source = Image.fromarray(img_rgb)
        tile_size, label_height, columns = 256, 32, 3
        rows = (len(candidates) + columns - 1) // columns
        sheet = Image.new("RGB", (columns * tile_size, rows * (tile_size + label_height)), "white")
        for candidate_id, candidate in enumerate(candidates):
            x1, y1, x2, y2 = candidate["box"]
            pad_x, pad_y = (x2 - x1) * 0.5, (y2 - y1) * 0.5
            crop_box = (
                max(0, int(x1 - pad_x)),
                max(0, int(y1 - pad_y)),
                min(source.width, int(x2 + pad_x)),
                min(source.height, int(y2 + pad_y)),
            )
            crop = ImageOps.contain(source.crop(crop_box), (tile_size, tile_size))
            col, row = candidate_id % columns, candidate_id // columns
            left, top = col * tile_size, row * (tile_size + label_height)
            sheet.paste(crop, (left + (tile_size - crop.width) // 2, top + label_height))
            draw = ImageDraw.Draw(sheet)
            draw.text((left + 8, top + 8), f"Candidate {candidate_id}", fill="black")
        return sheet

    def parse_response(raw):
        parsed = None
        parse_mode = "none"
        try:
            parsed = json.loads(raw.strip())
            parse_mode = "clean_json"
        except Exception:
            match = re.search(r"\{.*\}", raw or "", re.DOTALL)
            if match:
                try:
                    parsed = json.loads(match.group())
                    parse_mode = "embedded_json_object"
                except Exception:
                    pass
        kept = parsed.get("keep", []) if isinstance(parsed, dict) else []
        kept = kept if isinstance(kept, list) else []
        return kept, {"parse_mode": parse_mode, "raw_keep_count": len(kept)}

    def verify(img_rgb, candidates):
        prompt = (
            "Each numbered tile is an enlarged candidate crop from a street image. "
            "Keep every tile that contains a commercial advertisement or promotional display. "
            "Reject traffic signs, maps, arrival boards, safety notices, storefront names, menus, "
            "and informational signs. Return JSON only with this exact structure: "
            '{"keep": [{"id": 0, "reason": "short reason"}]}. '
            "Return {\"keep\": []} if none are advertisements. Do not return confidence scores."
        )
        messages = [{"role": "user", "content": [
            {"type": "image", "image": make_contact_sheet(img_rgb, candidates)},
            {"type": "text", "text": prompt},
        ]}]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = processor(text=[text], images=image_inputs, videos=video_inputs, return_tensors="pt").to("cuda")
        with torch.no_grad():
            output_ids = qwen.generate(**inputs, max_new_tokens=256, do_sample=False)
        generated = output_ids[0][inputs["input_ids"].shape[1]:]
        raw = processor.decode(generated, skip_special_tokens=True)
        approvals, diagnostics = parse_response(raw)

        kept, approved = [], []
        invalid = {"not_an_object": 0, "missing_id": 0, "unknown_id": 0}
        best_by_id = {}
        for approval in approvals:
            if not isinstance(approval, dict):
                invalid["not_an_object"] += 1
                continue
            try:
                candidate_id = int(approval["id"])
            except (KeyError, TypeError, ValueError):
                invalid["missing_id"] += 1
                continue
            if candidate_id < 0 or candidate_id >= len(candidates):
                invalid["unknown_id"] += 1
                continue
            verified_candidate = {
                **candidates[candidate_id],
                "qwen_reason": approval.get("reason", ""),
            }
            approved.append(verified_candidate)
            best_by_id[candidate_id] = verified_candidate
        kept = [best_by_id[candidate_id] for candidate_id in sorted(best_by_id)]
        diagnostics.update({"verified_count": len(kept), "rejected": invalid})
        return kept, approved, raw, diagnostics

    predictions, demo_images = [], {}
    for record in tqdm(records, desc="yolo+qwen verify"):
        img_bgr = cv2.imread(f"/data/yolo_dataset/images/{split}/{record['image_id']}.jpg")
        if img_bgr is None:
            continue
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

        started = time.perf_counter()
        candidates = yolo_predict(img_rgb)
        yolo_ms = (time.perf_counter() - started) * 1000

        auto_kept = [candidate for candidate in candidates if candidate["conf"] >= auto_keep_threshold]
        uncertain = [candidate for candidate in candidates if candidate["conf"] < auto_keep_threshold]
        qwen_ms, raw, diagnostics = 0.0, "", {"parse_mode": "skipped_no_yolo_candidates", "raw_keep_count": 0, "verified_count": 0, "rejected": {}}
        verified, approved = [], []
        if uncertain:
            started = time.perf_counter()
            verified, approved, raw, diagnostics = verify(img_rgb, uncertain)
            qwen_ms = (time.perf_counter() - started) * 1000
        elif candidates:
            diagnostics["parse_mode"] = "skipped_all_auto_kept"

        final_predictions = auto_kept + verified
        masks, segmentation_ms = [], 0.0
        if predictor is not None and final_predictions:
            started = time.perf_counter()
            predictor.set_image(img_rgb)
            for detection in final_predictions:
                predicted_masks, scores, _ = predictor.predict(
                    box=np.array(detection["box"], dtype=np.float32),
                    multimask_output=False,
                )
                masks.append(predicted_masks[int(np.argmax(scores))].astype(bool))
            segmentation_ms = (time.perf_counter() - started) * 1000

        predictions.append({
            "image_id": record["image_id"],
            "predictions": final_predictions,
            "mask_count": len(masks),
            "yolo_candidates": candidates,
            "auto_kept_candidates": auto_kept,
            "qwen_uncertain_candidates": uncertain,
            "qwen_approved_candidates": approved,
            "qwen_raw_response": raw,
            "qwen_diagnostics": diagnostics,
            "timings": {
                "yolo_candidates": {"mean_ms": yolo_ms},
                "qwen_verification": {"mean_ms": qwen_ms},
                "segmentation": {"mean_ms": segmentation_ms},
                "suppression": {"mean_ms": 0.0},
            },
        })

        if record["image_id"] in demo_image_ids and masks:
            blurred = cv2.GaussianBlur(img_rgb, (51, 51), 0)
            suppressed = img_rgb.copy()
            overlay = img_rgb.copy()
            for mask in masks:
                suppressed[mask] = blurred[mask]
                overlay[mask] = (0.55 * overlay[mask] + 0.45 * np.array([255, 80, 0])).astype(np.uint8)
            side_by_side = np.hstack([img_rgb, overlay, suppressed])
            ok, encoded = cv2.imencode(".jpg", cv2.cvtColor(side_by_side, cv2.COLOR_RGB2BGR))
            if ok:
                demo_images[f"{record['image_id']}.jpg"] = encoded.tobytes()
    return {"predictions": predictions, "demo_images": demo_images}


@app.local_entrypoint()
def main(
    split: str = "test",
    max_images: int = 0,
    shards: int = 20,
    yolo_conf_threshold: float = 0.10,
    auto_keep_threshold: float = 0.40,
    yolo_weights_path: str = "/yolo_outputs/yolo/ad_detector_yolov8s_1280_long/weights/best.pt",
    sample_mode: str = "head",
    segmenter: str = "none",
    demo_images: int = 12,
):
    import json
    from pathlib import Path

    with open(f"data/splits/{split}.json") as f:
        records = json.load(f)
    if max_images > 0 and sample_mode == "balanced":
        positives = [record for record in records if record.get("has_ad")]
        hard_negatives = [record for record in records if record.get("is_hard_neg")]
        positive_count = (max_images + 1) // 2
        records = positives[:positive_count] + hard_negatives[:max_images - positive_count]
    elif max_images > 0:
        records = records[:max_images]

    n = max(1, min(shards, len(records)))
    record_shards = [records[i::n] for i in range(n)]
    if segmenter not in {"none", "sam"}:
        raise ValueError("--segmenter must be 'none' or 'sam'")
    demo_image_ids = [record["image_id"] for record in records if record.get("has_ad")][:demo_images]
    if not demo_image_ids:
        demo_image_ids = [record["image_id"] for record in records[:demo_images]]
    suffix = "" if split == "test" else f"_{split}"
    base_name = "yolo_qwen_verify_sam2_blur" if segmenter == "sam" else "yolo_qwen_verify_none_blur"
    out_dir = Path(f"outputs/{base_name}{suffix}")
    out_dir.mkdir(parents=True, exist_ok=True)
    demo_dir = out_dir / "qualitative"
    if segmenter == "sam":
        demo_dir.mkdir(parents=True, exist_ok=True)

    predictions, failed = [], 0
    for result in run_yolo_qwen_verify.map(
        record_shards,
        kwargs={
            "split": split,
            "yolo_conf_threshold": yolo_conf_threshold,
            "auto_keep_threshold": auto_keep_threshold,
            "yolo_weights_path": yolo_weights_path,
            "segmenter": segmenter,
            "demo_image_ids": demo_image_ids,
        },
        return_exceptions=True,
    ):
        if isinstance(result, Exception):
            failed += 1
            print(f"  a shard failed: {result!r}")
            continue
        predictions.extend(result["predictions"])
        for filename, contents in result["demo_images"].items():
            (demo_dir / filename).write_bytes(contents)
        with open(out_dir / "predictions.json", "w") as f:
            json.dump(predictions, f)

    print(
        f"Done: {len(predictions)} predictions saved to {out_dir}/predictions.json"
        + (f" ({failed} shard(s) failed)" if failed else "")
    )
    if segmenter == "sam":
        print(f"Qualitative examples saved to {demo_dir}")
