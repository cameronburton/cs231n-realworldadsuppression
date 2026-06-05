import modal


app = modal.App("cs231n-yolo-long-train")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1", "libglib2.0-0")
    .pip_install("ultralytics>=8.2", "pyyaml")
)

data_vol = modal.Volume.from_name("cs231n-data", create_if_missing=False)
output_vol = modal.Volume.from_name("cs231n-yolo-outputs", create_if_missing=True)


@app.function(
    gpu="A10G",
    image=image,
    volumes={"/data": data_vol, "/outputs": output_vol},
    timeout=43200,
)
def train(
    model_name: str = "yolov8s.pt",
    epochs: int = 100,
    imgsz: int = 1280,
    batch: int = 8,
    patience: int = 25,
    experiment_name: str = "ad_detector_yolov8s_1280_long",
) -> dict[str, bytes]:
    import tempfile
    from pathlib import Path

    import yaml
    from ultralytics import YOLO

    with open("/data/yolo_dataset/dataset.yaml") as f:
        dataset = yaml.safe_load(f)
    dataset["path"] = "/data/yolo_dataset"

    with tempfile.TemporaryDirectory() as tmp_dir:
        dataset_yaml = Path(tmp_dir) / "dataset.yaml"
        with open(dataset_yaml, "w") as f:
            yaml.safe_dump(dataset, f)

        model = YOLO(model_name)
        model.train(
            data=str(dataset_yaml),
            epochs=epochs,
            imgsz=imgsz,
            batch=batch,
            device=0,
            workers=4,
            patience=patience,
            project="/outputs/yolo",
            name=experiment_name,
            save_period=10,
            plots=True,
            exist_ok=False,
        )

    output_vol.commit()
    run_dir = Path("/outputs/yolo") / experiment_name
    artifact_paths = [
        "args.yaml",
        "results.csv",
        "results.png",
        "confusion_matrix.png",
        "confusion_matrix_normalized.png",
        "F1_curve.png",
        "P_curve.png",
        "PR_curve.png",
        "R_curve.png",
        "weights/best.pt",
        "weights/last.pt",
    ]
    artifacts = {}
    for relative_path in artifact_paths:
        path = run_dir / relative_path
        if path.exists():
            artifacts[relative_path] = path.read_bytes()
    return artifacts


@app.local_entrypoint()
def main(
    model_name: str = "yolov8s.pt",
    epochs: int = 100,
    imgsz: int = 1280,
    batch: int = 8,
    patience: int = 25,
    experiment_name: str = "ad_detector_yolov8s_1280_long",
):
    from pathlib import Path

    artifacts = train.remote(
        model_name=model_name,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        patience=patience,
        experiment_name=experiment_name,
    )
    local_dir = Path("outputs/yolo") / experiment_name
    for relative_path, contents in artifacts.items():
        path = local_dir / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(contents)

    print(f"Downloaded {len(artifacts)} artifacts to {local_dir}")
    print(f"Best weights: {local_dir / 'weights/best.pt'}")
    print(f"Training curves: {local_dir / 'results.png'}")
