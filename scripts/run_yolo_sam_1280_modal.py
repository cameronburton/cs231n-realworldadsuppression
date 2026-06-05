import modal


app = modal.App("cs231n-yolo-sam-1280")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "wget", "libgl1", "libglib2.0-0")
    .pip_install(
        "torch==2.2.2",
        "torchvision==0.17.2",
        "ultralytics>=8.2",
        "opencv-python-headless>=4.9",
        "numpy==1.26.4",
        "tqdm>=4.66",
        "hydra-core>=1.3.2",
        "iopath>=0.1.9",
    )
    .run_commands(
        "pip install --upgrade pip",
        "pip install git+https://github.com/facebookresearch/segment-anything-2.git --no-deps --no-build-isolation",
        "pip install 'numpy<2.0' --force-reinstall",
        "mkdir -p /checkpoints",
        "wget -q -O /checkpoints/sam2_hiera_small.pt https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_small.pt",
    )
)

data_vol = modal.Volume.from_name("cs231n-data", create_if_missing=False)
yolo_vol = modal.Volume.from_name("cs231n-yolo-outputs", create_if_missing=False)


@app.function(
    image=image,
    gpu="A10G",
    timeout=7200,
    retries=2,
    volumes={"/data": data_vol, "/yolo_outputs": yolo_vol},
)
def run_yolo_sam(
    records: list,
    split: str = "test",
    yolo_weights_path: str = "/yolo_outputs/yolo/ad_detector_yolov8s_1280_long/weights/best.pt",
    demo_image_ids: list[str] | None = None,
) -> dict:
    import time

    import cv2
    import numpy as np
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    from tqdm import tqdm
    from ultralytics import YOLO

    yolo = YOLO(yolo_weights_path)
    sam_model = build_sam2("sam2_hiera_s.yaml", "/checkpoints/sam2_hiera_small.pt", device="cuda")
    predictor = SAM2ImagePredictor(sam_model)
    demo_image_ids = set(demo_image_ids or [])

    predictions, demo_images = [], {}
    for record in tqdm(records, desc="yolo1280+sam2"):
        image_path = f"/data/yolo_dataset/images/{split}/{record['image_id']}.jpg"
        image_bgr = cv2.imread(image_path)
        if image_bgr is None:
            continue
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

        started = time.perf_counter()
        result = yolo(image_rgb, conf=0.25, iou=0.45, verbose=False)[0]
        proposal_ms = (time.perf_counter() - started) * 1000

        boxes, detections = [], []
        if result.boxes is not None and len(result.boxes) > 0:
            for box, conf, cls in zip(
                result.boxes.xyxy.cpu().numpy(),
                result.boxes.conf.cpu().numpy(),
                result.boxes.cls.cpu().numpy(),
            ):
                boxes.append(box.tolist())
                detections.append({"box": box.tolist(), "conf": float(conf), "class_id": int(cls)})

        masks, segmentation_ms = [], 0.0
        if boxes:
            started = time.perf_counter()
            predictor.set_image(image_rgb)
            for box in boxes:
                predicted_masks, scores, _ = predictor.predict(
                    box=np.array(box, dtype=np.float32),
                    multimask_output=False,
                )
                masks.append(predicted_masks[int(np.argmax(scores))].astype(bool))
            segmentation_ms = (time.perf_counter() - started) * 1000

        predictions.append({
            "image_id": record["image_id"],
            "predictions": detections,
            "mask_count": len(masks),
            "timings": {
                "proposal": {"mean_ms": proposal_ms},
                "segmentation": {"mean_ms": segmentation_ms},
                "suppression": {"mean_ms": 0.0},
            },
        })

        if record["image_id"] in demo_image_ids and masks:
            blurred = cv2.GaussianBlur(image_rgb, (51, 51), 0)
            suppressed = image_rgb.copy()
            overlay = image_rgb.copy()
            for mask in masks:
                suppressed[mask] = blurred[mask]
                overlay[mask] = (0.55 * overlay[mask] + 0.45 * np.array([255, 80, 0])).astype(np.uint8)
            side_by_side = np.hstack([image_rgb, overlay, suppressed])
            ok, encoded = cv2.imencode(".jpg", cv2.cvtColor(side_by_side, cv2.COLOR_RGB2BGR))
            if ok:
                demo_images[f"{record['image_id']}.jpg"] = encoded.tobytes()

    return {"predictions": predictions, "demo_images": demo_images}


@app.local_entrypoint()
def main(
    split: str = "test",
    max_images: int = 0,
    shards: int = 20,
    demo_images: int = 12,
    yolo_weights_path: str = "/yolo_outputs/yolo/ad_detector_yolov8s_1280_long/weights/best.pt",
):
    import json
    from pathlib import Path

    with open(f"data/splits/{split}.json") as f:
        records = json.load(f)
    if max_images > 0:
        records = records[:max_images]

    demo_image_ids = [record["image_id"] for record in records if record.get("has_ad")][:demo_images]
    if not demo_image_ids:
        demo_image_ids = [record["image_id"] for record in records[:demo_images]]
    n = max(1, min(shards, len(records)))
    record_shards = [records[index::n] for index in range(n)]
    suffix = "" if split == "test" else f"_{split}"
    out_dir = Path(f"outputs/yolo_1280_sam2_blur{suffix}")
    demo_dir = out_dir / "qualitative"
    demo_dir.mkdir(parents=True, exist_ok=True)

    predictions, failed = [], 0
    for result in run_yolo_sam.map(
        record_shards,
        kwargs={
            "split": split,
            "yolo_weights_path": yolo_weights_path,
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
        with (out_dir / "predictions.json").open("w") as f:
            json.dump(predictions, f)

    print(
        f"Done: {len(predictions)} predictions saved to {out_dir / 'predictions.json'}"
        + (f" ({failed} shard(s) failed)" if failed else "")
    )
    print(f"Qualitative examples saved to {demo_dir}")
