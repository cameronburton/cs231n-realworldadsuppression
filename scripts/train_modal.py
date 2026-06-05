import modal

app = modal.App("cs231n-yolo-train")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install(["libgl1", "libglib2.0-0"])
    .pip_install("ultralytics>=8.2", "pyyaml")
)

data_vol    = modal.Volume.from_name("cs231n-data")
output_vol  = modal.Volume.from_name("cs231n-yolo-outputs", create_if_missing=True)


@app.function(
    gpu="A10G",
    image=image,
    volumes={"/data": data_vol, "/outputs": output_vol},
    timeout=18000,
)
def train():
    import yaml
    from pathlib import Path
    from ultralytics import YOLO

    
    ds_yaml = Path("/data/yolo_dataset/dataset.yaml")
    with open(ds_yaml) as f:
        ds = yaml.safe_load(f)
    ds["path"] = "/data/yolo_dataset"
    with open(ds_yaml, "w") as f:
        yaml.dump(ds, f)

    model = YOLO("yolov8s.pt")
    model.train(
        data=str(ds_yaml),
        epochs=50,
        imgsz=640,
        batch=16,
        device=0,
        workers=4,
        patience=15,
        project="/outputs/yolo",
        name="ad_detector",
        save_period=10,
    )

    output_vol.commit()
    print("Done. Weights at /outputs/yolo/ad_detector/weights/best.pt")


@app.local_entrypoint()
def main():
    train.remote()
