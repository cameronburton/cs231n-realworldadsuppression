import sys, argparse
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from rich.table import Table
from rich.console import Console

from src.evaluation.detection_metrics import compute_detection_metrics
from src.evaluation.latency import LatencyProfiler
from src.utils.io import load_json
from src.utils.logging import get_logger

log = get_logger(__name__)
console = Console()


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--results-dir", required=True,
                   help="Path to experiment output dir, e.g. outputs/yolo_none_blur")
    p.add_argument("--split", choices=["train","val","test"], default="test")
    return p.parse_args()


def main():
    args = parse_args()
    results_dir = Path(args.results_dir)

    preds_raw  = load_json(str(results_dir / "predictions.json"))
    gt_records = load_json(f"data/splits/{args.split}.json")

    # Align predictions to ground truth by image_id
    gt_by_id = {r["image_id"]: r for r in gt_records}

    preds, targets = [], []
    profiler = LatencyProfiler()

    for p in preds_raw:
        iid = p["image_id"]
        if iid not in gt_by_id:
            continue
        gt = gt_by_id[iid]

        preds.append(p["predictions"])
        targets.append([{"box": b, "class_id": 0} for b in gt["boxes"]])

        for stage, t in p["timings"].items():
            profiler.record(stage, t["mean_ms"])

    # Detection metrics
    metrics = compute_detection_metrics(preds, targets)

    # Hard-negative FP rate
    hn_records = [r for r in gt_records if r["is_hard_neg"]]
    hn_ids = {r["image_id"] for r in hn_records}
    hn_preds = [p for p in preds_raw if p["image_id"] in hn_ids]
    hn_fp = sum(1 for p in hn_preds if len(p["predictions"]) > 0)
    hn_fp_rate = hn_fp / len(hn_preds) if hn_preds else 0.0

    
    table = Table(title=f"Results: {results_dir.name}")
    table.add_column("Metric", style="cyan")
    table.add_column("Value",  style="green")

    table.add_row("mAP",              f"{metrics['mAP']:.4f}")
    table.add_row("AP50",             f"{metrics['AP50']:.4f}")
    table.add_row("AP75",             f"{metrics['AP75']:.4f}")
    table.add_row("mAR@100",          f"{metrics['recall']:.4f}")
    table.add_row("Hard-neg FP rate", f"{hn_fp_rate:.4f}  ({hn_fp}/{len(hn_preds)} images)")

    latency = profiler.summary()
    for stage, t in latency.items():
        table.add_row(f"Latency: {stage}", f"{t['mean_ms']:.1f} ms  ({t['fps']:.1f} FPS)")
    total_ms = profiler.total_mean_ms()
    total_fps = 1000.0 / total_ms if total_ms > 0 else float("inf")
    table.add_row("Latency: total", f"{total_ms:.1f} ms  ({total_fps:.1f} FPS)")

    console.print(table)


if __name__ == "__main__":
    main()
