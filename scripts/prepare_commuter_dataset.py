import argparse
import json
import subprocess
from pathlib import Path

from PIL import Image, ImageOps


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".heic"}
VIDEO_EXTENSIONS = {".mov", ".mp4", ".m4v"}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Prepare the NYC commuter captures as an unlabeled evaluation split."
    )
    parser.add_argument("--source-dir", default="data/Commuter_dataset")
    parser.add_argument("--split-name", default="commuter")
    parser.add_argument("--output-dir", default="data/yolo_dataset/images/commuter")
    parser.add_argument("--manifest", default="data/splits/commuter.json")
    parser.add_argument(
        "--annotation-template",
        default="data/commuter_annotations_template.json",
        help="Optional box-annotation template for later quantitative evaluation.",
    )
    return parser.parse_args()


def save_normalized_image(source: Path, destination: Path) -> tuple[int, int]:
    with Image.open(source) as image:
        normalized = ImageOps.exif_transpose(image).convert("RGB")
        normalized.save(destination, format="JPEG", quality=95)
        return normalized.size


def save_first_video_frame(source: Path, destination: Path) -> tuple[int, int]:
    try:
        subprocess.run(
            [
                "ffmpeg", "-loglevel", "error", "-y", "-i", str(source),
                "-frames:v", "1", str(destination),
            ],
            check=True,
        )
    except FileNotFoundError as exc:
        raise RuntimeError("ffmpeg is required to extract frames from commuter videos") from exc
    with Image.open(destination) as image:
        return image.size


def prepare(args) -> list[dict]:
    source_dir = Path(args.source_dir)
    output_dir = Path(args.output_dir)
    manifest_path = Path(args.manifest)
    annotation_template_path = Path(args.annotation_template)

    if not source_dir.exists():
        raise FileNotFoundError(f"Commuter dataset directory does not exist: {source_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    annotation_template_path.parent.mkdir(parents=True, exist_ok=True)

    records = []
    for source in sorted(path for path in source_dir.iterdir() if path.is_file()):
        suffix = source.suffix.lower()
        if suffix not in IMAGE_EXTENSIONS | VIDEO_EXTENSIONS:
            continue

        is_video_frame = suffix in VIDEO_EXTENSIONS
        image_id = f"commuter_{source.stem}"
        if is_video_frame:
            image_id += "_frame000"
        destination = output_dir / f"{image_id}.jpg"

        if is_video_frame:
            width, height = save_first_video_frame(source, destination)
        else:
            width, height = save_normalized_image(source, destination)

        records.append({
            "image_id": image_id,
            "image_path": str(destination),
            "width": width,
            "height": height,
            "boxes": [],
            "has_ad": None,
            "is_hard_neg": False,
            "is_labeled": False,
            "source_file": str(source),
            "source_type": "video_first_frame" if is_video_frame else "photo",
        })

    if not records:
        raise ValueError(f"No supported images or videos found in {source_dir}")

    manifest_path.write_text(json.dumps(records, indent=2) + "\n")
    if not annotation_template_path.exists():
        annotation_template_path.write_text(json.dumps(records, indent=2) + "\n")

    photos = sum(record["source_type"] == "photo" for record in records)
    frames = sum(record["source_type"] == "video_first_frame" for record in records)
    print(f"Prepared {len(records)} commuter evaluation images: {photos} photos and {frames} extracted video frames.")
    print(f"Images: {output_dir}")
    print(f"Unlabeled manifest: {manifest_path}")
    print(f"Annotation template: {annotation_template_path}")
    return records


def main():
    prepare(parse_args())


if __name__ == "__main__":
    main()
