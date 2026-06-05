import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm

from src.utils.logging import get_logger

log = get_logger(__name__)


def make_demo_video(
    input_path: str,
    output_path: str,
    pipeline,           # ImagePipeline instance
    side_by_side: bool = True,
):
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {input_path}")

    fps    = cap.get(cv2.CAP_PROP_FPS) or 30
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    out_w  = width * 2 if side_by_side else width

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        output_path,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (out_w, height),
    )

    for _ in tqdm(range(total), desc="Rendering video"):
        ok, frame = cap.read()
        if not ok:
            break
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = pipeline.run(rgb)

        if side_by_side:
            from src.visualization.make_side_by_side import make_side_by_side
            out_frame = make_side_by_side(rgb, result)
        else:
            out_frame = result.suppressed

        writer.write(cv2.cvtColor(out_frame, cv2.COLOR_RGB2BGR))

    cap.release()
    writer.release()
    log.info(f"Demo video saved to {output_path}")
