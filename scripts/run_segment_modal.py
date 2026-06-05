import modal

app = modal.App("cs231n-segment")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install(["git", "wget"])
    .pip_install([
        "torch==2.2.2", "torchvision==0.17.2",
        "ultralytics>=8.2",
        "opencv-python-headless>=4.9",
        "numpy==1.26.4",
        "tqdm>=4.66",
        "hydra-core>=1.3.2",
        "iopath>=0.1.9",
    ])
    .run_commands([
        "pip install --upgrade pip",
        "pip install git+https://github.com/facebookresearch/segment-anything-2.git --no-deps --no-build-isolation",
        "pip uninstall -y opencv-python && pip install opencv-python-headless --force-reinstall",
        "pip install 'numpy<2.0' --force-reinstall",
        "mkdir -p /checkpoints",
        "wget -q -O /checkpoints/sam2_hiera_small.pt https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_small.pt",
    ])
)

data_vol = modal.Volume.from_name("cs231n-data", create_if_missing=False)
yolo_vol = modal.Volume.from_name("cs231n-yolo-outputs", create_if_missing=False)


@app.function(
    image=image,
    gpu="A10G",
    timeout=7200,
    volumes={"/data": data_vol, "/yolo_outputs": yolo_vol},
)
def run_yolo_sam(records: list, split: str = "test") -> list:
    import time
    import numpy as np
    import cv2
    from tqdm import tqdm
    from ultralytics import YOLO
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    yolo = YOLO("/yolo_outputs/yolo/ad_detector/weights/last.pt")
    sam2_model = build_sam2("sam2_hiera_s.yaml", "/checkpoints/sam2_hiera_small.pt", device="cuda")
    predictor = SAM2ImagePredictor(sam2_model)

    predictions = []
    for r in tqdm(records, desc="yolo+sam"):
        img_path = f"/data/yolo_dataset/images/{split}/{r['image_id']}.jpg"
        img_bgr = cv2.imread(img_path)
        if img_bgr is None:
            continue
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

        t0 = time.perf_counter()
        yolo_out = yolo(img_rgb, conf=0.25, iou=0.45, verbose=False)
        proposal_ms = (time.perf_counter() - t0) * 1000

        boxes, preds = [], []
        if yolo_out[0].boxes is not None and len(yolo_out[0].boxes) > 0:
            for box, conf, cls in zip(
                yolo_out[0].boxes.xyxy.cpu().numpy(),
                yolo_out[0].boxes.conf.cpu().numpy(),
                yolo_out[0].boxes.cls.cpu().numpy(),
            ):
                boxes.append(box.tolist())
                preds.append({"box": box.tolist(), "conf": float(conf), "class_id": int(cls)})

        seg_ms = 0.0
        if boxes:
            t1 = time.perf_counter()
            predictor.set_image(img_rgb)
            for box in boxes:
                m, scores, _ = predictor.predict(
                    box=np.array(box, dtype=np.float32),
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
def main():
    import json
    from pathlib import Path

    split = "test"
    with open(f"data/splits/{split}.json") as f:
        records = json.load(f)

    print(f"Sending {len(records)} images to Modal...")
    predictions = run_yolo_sam.remote(records=records, split=split)

    out_dir = Path("outputs/yolo_sam_blur")
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "predictions.json", "w") as f:
        json.dump(predictions, f)
    print(f"Saved {len(predictions)} predictions to {out_dir}/predictions.json")
