import modal

app = modal.App("cs231n-qwen")

image = (
    modal.Image.from_registry(
        "pytorch/pytorch:2.4.1-cuda12.1-cudnn9-devel",
        add_python="3.11",
    )
    .apt_install("git", "wget")
    # Python packages go through pip_install (args passed as a list, never a
    # shell) so the ">=" version pins are actually applied. Qwen2.5-VL needs
    # transformers >= 4.49.
    .pip_install(
        # Qwen2.5-VL needs >=4.49; torch 2.4.1 in this base image needs <4.52
        # (4.52+ requires torch 2.5's torch.distributed.tensor).
        "transformers>=4.49,<4.52",
        "accelerate>=0.27",
        "qwen-vl-utils",
        "Pillow>=10.0",
        "tqdm>=4.66",
        "hydra-core>=1.3.2",
        "iopath>=0.1.9",
    )
    # These have no shell metacharacters, so run_commands is safe here.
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


@app.function(
    image=image,
    gpu="A10G",
    timeout=7200,        # per shard, not the whole job
    retries=2,           # auto-retry a shard on transient failure
    volumes={
        "/data": data_vol,
        "/root/.cache/huggingface": hf_cache_vol,
    },
)
def run_qwen(records: list, split: str = "test", use_sam: bool = False) -> list:
    import json
    import re
    import time
    import numpy as np
    import cv2
    from tqdm import tqdm
    from PIL import Image
    import torch
    # Note the underscore: Qwen2_5_VL (matches the "qwen2_5_vl" model type).
    # transformers is pinned >=4.49 in the image, so this class is always present.
    from transformers import Qwen2_5_VLForConditionalGeneration as QwenVL
    from transformers import AutoProcessor
    from qwen_vl_utils import process_vision_info

    SYSTEM_PROMPT = (
        "Identify all possible advertisement or promotional display regions in this image.\n\n"
        "Include: billboards, posters, wall ads, digital ad screens, product advertisements, "
        "movie/show posters, branded promotional panels, banners, ads on bus shelters, subway walls, "
        "kiosks, and storefront windows. Return uncertain candidates too if they may be advertisements.\n\n"
        "Do not include: traffic signs, subway maps, safety signs, train arrival boards, restaurant menus, "
        "purely navigational signs.\n\n"
        "Return JSON only:\n"
        '[{"label": "advertisement", "bbox": [x1, y1, x2, y2], "confidence": 0.0-1.0, "reason": "short reason"}]'
    )

    print("Loading Qwen2.5-VL-7B-Instruct...")
    # Cap the per-image vision-token count. Default is 4-16384 tokens/image, and
    # high-res inputs blow up the visual encoder's attention (the CUDA OOM). The
    # 256-1280 range is the recommended balance of detail vs. memory; bump
    # max_pixels up if small ads get missed (and watch GPU memory).
    min_pixels = 256 * 28 * 28
    max_pixels = 1280 * 28 * 28
    processor = AutoProcessor.from_pretrained(
        "Qwen/Qwen2.5-VL-7B-Instruct",
        min_pixels=min_pixels,
        max_pixels=max_pixels,
        use_fast=True,
    )
    model = QwenVL.from_pretrained(
        "Qwen/Qwen2.5-VL-7B-Instruct",
        torch_dtype=torch.bfloat16,
        device_map="cuda",
    )
    model.eval()
    print("Qwen loaded.")

    sam_predictor = None
    if use_sam:
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor
        sam2_model = build_sam2("sam2_hiera_s.yaml", "/checkpoints/sam2_hiera_small.pt", device="cuda")
        sam_predictor = SAM2ImagePredictor(sam2_model)
        print("SAM2 loaded.")

    def qwen_predict(img_rgb, img_w, img_h):
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": [
                {"type": "image", "image": Image.fromarray(img_rgb)},
                {"type": "text", "text": "Identify all advertisement and promotional display regions. Return JSON only."},
            ]},
        ]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = processor(
            text=[text], images=image_inputs, videos=video_inputs, return_tensors="pt"
        ).to("cuda")
        with torch.no_grad():
            output_ids = model.generate(**inputs, max_new_tokens=512, temperature=0.1, do_sample=True)
        generated = output_ids[0][inputs["input_ids"].shape[1]:]
        raw = processor.decode(generated, skip_special_tokens=True)

        # 3-level JSON parse — new format is a top-level array with bbox/confidence fields
        ads = None
        try:
            parsed = json.loads(raw.strip())
            ads = parsed if isinstance(parsed, list) else parsed.get("ads", [])
        except Exception:
            pass
        if ads is None:
            m = re.search(r'\[.*\]', raw, re.DOTALL)
            if m:
                try:
                    parsed = json.loads(m.group())
                    if isinstance(parsed, list):
                        ads = parsed
                except Exception:
                    pass
        if ads is None:
            boxes = re.findall(r'\[\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\]', raw)
            ads = [{"bbox": [int(v) for v in b], "confidence": 1.0} for b in boxes]

        # Scale coords from Qwen's resized image space back to original image dimensions
        import math
        def _floor_f(n, f): return math.floor(n / f) * f
        def _ceil_f(n, f):  return math.ceil(n / f) * f
        def _round_f(n, f): return round(n / f) * f
        h_r = max(28, _round_f(img_h, 28))
        w_r = max(28, _round_f(img_w, 28))
        if h_r * w_r > max_pixels:
            beta = math.sqrt((img_h * img_w) / max_pixels)
            h_r = _floor_f(img_h / beta, 28)
            w_r = _floor_f(img_w / beta, 28)
        elif h_r * w_r < min_pixels:
            beta = math.sqrt(min_pixels / (img_h * img_w))
            h_r = _ceil_f(img_h * beta, 28)
            w_r = _ceil_f(img_w * beta, 28)
        sy, sx = img_h / h_r, img_w / w_r

        dets = []
        for ad in (ads or []):
            box = ad.get("bbox", ad.get("box", []))
            if len(box) != 4:
                continue
            x1, y1, x2, y2 = float(box[0])*sx, float(box[1])*sy, float(box[2])*sx, float(box[3])*sy
            x1, x2 = max(0.0, min(x1, img_w)), max(0.0, min(x2, img_w))
            y1, y2 = max(0.0, min(y1, img_h)), max(0.0, min(y2, img_h))
            if (x2 - x1) * (y2 - y1) < 500:
                continue
            dets.append({"box": [x1, y1, x2, y2], "conf": float(ad.get("confidence", 1.0)), "class_id": 0})
        return dets

    predictions = []
    for r in tqdm(records, desc="qwen"):
        img_path = f"/data/yolo_dataset/images/{split}/{r['image_id']}.jpg"
        img_bgr = cv2.imread(img_path)
        if img_bgr is None:
            continue
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        h, w = img_rgb.shape[:2]

        t0 = time.perf_counter()
        preds = qwen_predict(img_rgb, w, h)
        proposal_ms = (time.perf_counter() - t0) * 1000

        seg_ms = 0.0
        if sam_predictor and preds:
            t1 = time.perf_counter()
            sam_predictor.set_image(img_rgb)
            for p in preds:
                sam_predictor.predict(
                    box=np.array(p["box"], dtype=np.float32),
                    multimask_output=False,
                )
            seg_ms = (time.perf_counter() - t1) * 1000

        predictions.append({
            "image_id": r["image_id"],
            "predictions": preds,
            "timings": {
                "proposal": {"mean_ms": proposal_ms},
                "segmentation": {"mean_ms": seg_ms},
                "suppression": {"mean_ms": 0.0},
            },
        })

    return predictions


@app.local_entrypoint()
def main(split: str = "test", max_images: int = 0, segmenter: str = "none", shards: int = 20):
    import json
    from pathlib import Path

    with open(f"data/splits/{split}.json") as f:
        records = json.load(f)
    if max_images > 0:
        records = records[:max_images]

    use_sam = segmenter == "sam"
    exp_name = f"qwen_v2_{'sam' if use_sam else 'none'}_blur"

    # Split the records into shards and run them on separate GPU containers in
    # parallel. Each container loads the model once, then processes its shard.
    # Round-robin slicing (records[i::n]) keeps the shards evenly sized.
    n = max(1, min(shards, len(records)))
    record_shards = [records[i::n] for i in range(n)]
    print(f"Running {exp_name}: {len(records)} images across {n} parallel containers...")

    out_dir = Path(f"outputs/{exp_name}")
    out_dir.mkdir(parents=True, exist_ok=True)

    predictions = []
    failed = 0
    # return_exceptions=True: one bad shard won't kill the whole run; we collect
    # everything that succeeds and report the rest.
    for result in run_qwen.map(
        record_shards,
        kwargs={"split": split, "use_sam": use_sam},
        return_exceptions=True,
    ):
        if isinstance(result, Exception):
            failed += 1
            print(f"  a shard failed: {result!r}")
            continue
        predictions.extend(result)
        # Checkpoint after every completed shard so a late failure doesn't throw
        # away the work already done.
        with open(out_dir / "predictions.json", "w") as f:
            json.dump(predictions, f)

    print(
        f"Done: {len(predictions)} predictions saved to {out_dir}/predictions.json"
        + (f" ({failed} shard(s) failed)" if failed else "")
    )