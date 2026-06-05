import csv
import json
from pathlib import Path


OUTPUT_DIR = Path("outputs/results_summary")
GT_PATH = Path("data/splits/test.json")
TRAINING_CSV = Path(
    "outputs/yolo/ad_detector_yolov8s_1280_long/"
    "ad_detector_yolov8s_1280_long/results.csv"
)

EXPERIMENTS = [
    {
        "id": "yolo_640_baseline",
        "label": "YOLOv8s 640px baseline",
        "path": "outputs/yolo_none_blur_640_old/predictions.json",
        "group": "Full test-set results",
        "status": "report",
        "notes": "Original 50-epoch supervised YOLO baseline with box blur.",
    },
    {
        "id": "yolo_640_sam",
        "label": "YOLOv8s 640px + SAM2",
        "path": "outputs/yolo_sam_blur/predictions.json",
        "group": "Full test-set results",
        "status": "report",
        "notes": "Original YOLO boxes with SAM2 segmentation latency. Detection boxes are expected to match the baseline.",
    },
    {
        "id": "qwen_zero_shot",
        "label": "Qwen2.5-VL zero-shot proposer",
        "path": "outputs/qwen_none_blur/predictions.json",
        "group": "Full test-set results",
        "status": "report",
        "notes": "Standalone Qwen proposal baseline.",
    },
    {
        "id": "yolo_1280_long",
        "label": "YOLOv8s 1280px long-training baseline",
        "path": "outputs/yolo_none_blur/predictions.json",
        "group": "Full test-set results",
        "status": "report",
        "notes": "Retrained higher-resolution YOLO baseline using the downloaded best checkpoint.",
    },
    {
        "id": "yolo_1280_sam",
        "label": "YOLOv8s 1280px long-training baseline + SAM2",
        "path": "outputs/yolo_1280_sam2_blur/predictions.json",
        "group": "Full test-set results",
        "status": "report",
        "notes": "Retrained YOLO boxes with SAM2 masks for qualitative mask-based suppression. The dataset has no ground-truth masks, so segmentation quality is evaluated qualitatively.",
    },
    {
        "id": "yolo_qwen_verify_pre_cascade",
        "label": "YOLO 1280px -> Qwen verifier (pre-cascade)",
        "path": "outputs/yolo_qwen_verify_none_blur/predictions.json",
        "group": "Full test-set results",
        "status": "report-with-caveat",
        "notes": "Full saved verifier output before the confidence-aware auto-keep cascade. Qwen filters all low-threshold YOLO candidates.",
    },
    {
        "id": "yolo_qwen_verify_cascade_sam",
        "label": "YOLO 1280px -> confidence-aware Qwen verifier -> SAM2",
        "path": "outputs/yolo_qwen_verify_sam2_blur/predictions.json",
        "group": "Full test-set results",
        "status": "report",
        "notes": "Final hybrid cascade: low-threshold YOLO proposals, automatic retention of high-confidence detections, Qwen verification of uncertain detections, and SAM2 mask generation.",
    },
    {
        "id": "qwen_yolo_crop_sample",
        "label": "Qwen proposer -> YOLO crop refinement",
        "path": "outputs/qwen_yolo_none_blur/predictions.json",
        "group": "Exploratory sample results",
        "status": "sample-only",
        "notes": "Qwen-first crop ablation on a 100-image sample. Not directly comparable to full test-set runs.",
    },
    {
        "id": "yolo_qwen_verify_cascade_balanced_sample",
        "label": "YOLO 1280px -> confidence-aware Qwen verifier",
        "path": "outputs/yolo_qwen_verify_cascade_balanced100/predictions.json",
        "group": "Exploratory sample results",
        "status": "sample-only",
        "notes": "Balanced 100-image cascade smoke test with 50 ad-positive images and 50 hard negatives.",
    },
    {
        "id": "qwen_v2_debug",
        "label": "Qwen v2 coordinate-debug run",
        "path": "outputs/qwen_v2_none_blur/predictions.json",
        "group": "Excluded debug runs",
        "status": "exclude",
        "notes": "Coordinate/parsing debug output. Exclude from final model comparison.",
    },
    {
        "id": "qwen_fixed_debug",
        "label": "Qwen fixed-coordinate debug run",
        "path": "outputs/qwen_none_blur_fixed/predictions.json",
        "group": "Excluded debug runs",
        "status": "exclude",
        "notes": "Post-hoc coordinate experiment produced invalid localization. Exclude from final model comparison.",
    },
]


def box_iou(left, right):
    x1, y1 = max(left[0], right[0]), max(left[1], right[1])
    x2, y2 = min(left[2], right[2]), min(left[3], right[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    left_area = max(0.0, left[2] - left[0]) * max(0.0, left[3] - left[1])
    right_area = max(0.0, right[2] - right[0]) * max(0.0, right[3] - right[1])
    union = left_area + right_area - intersection
    return intersection / union if union else 0.0


def match_predictions(predictions, targets, threshold=0.50):
    matched = set()
    true_positives = 0
    for prediction in sorted(predictions, key=lambda item: item.get("conf", 1.0), reverse=True):
        scores = [
            box_iou(prediction["box"], target) if index not in matched else -1.0
            for index, target in enumerate(targets)
        ]
        if scores and max(scores) >= threshold:
            matched.add(max(range(len(scores)), key=lambda index: scores[index]))
            true_positives += 1
    return true_positives, len(predictions) - true_positives, len(targets) - len(matched)


def summarize_predictions(path, gt_by_id):
    with open(path) as f:
        rows = json.load(f)

    true_positives = false_positives = false_negatives = 0
    hard_negative_images = hard_negative_images_with_detections = 0
    timings = {}
    for row in rows:
        target = gt_by_id[row["image_id"]]
        tp, fp, fn = match_predictions(row.get("predictions", []), target.get("boxes", []))
        true_positives += tp
        false_positives += fp
        false_negatives += fn
        if target.get("is_hard_neg"):
            hard_negative_images += 1
            hard_negative_images_with_detections += bool(row.get("predictions"))
        for stage, values in row.get("timings", {}).items():
            timings.setdefault(stage, []).append(float(values.get("mean_ms", 0.0)))

    precision = true_positives / (true_positives + false_positives) if true_positives + false_positives else 0.0
    recall = true_positives / (true_positives + false_negatives) if true_positives + false_negatives else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    hard_negative_rate = (
        hard_negative_images_with_detections / hard_negative_images
        if hard_negative_images else None
    )
    mean_timings = {stage: sum(values) / len(values) for stage, values in timings.items()}
    return {
        "images": len(rows),
        "detections": sum(len(row.get("predictions", [])) for row in rows),
        "true_positives_iou50": true_positives,
        "false_positives_iou50": false_positives,
        "false_negatives_iou50": false_negatives,
        "precision_iou50": precision,
        "recall_iou50": recall,
        "f1_iou50": f1,
        "hard_negative_images_with_detections": hard_negative_images_with_detections,
        "hard_negative_images": hard_negative_images,
        "hard_negative_detection_rate": hard_negative_rate,
        "mean_stage_latency_ms": mean_timings,
        "mean_total_latency_ms": sum(mean_timings.values()),
    }


def load_best_training_epoch():
    if not TRAINING_CSV.exists():
        return None
    with TRAINING_CSV.open(newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return None
    best = max(rows, key=lambda row: float(row["metrics/mAP50-95(B)"]))
    return {
        "completed_epochs": len(rows),
        "best_epoch": int(float(best["epoch"])),
        "precision": float(best["metrics/precision(B)"]),
        "recall": float(best["metrics/recall(B)"]),
        "mAP50": float(best["metrics/mAP50(B)"]),
        "mAP50_95": float(best["metrics/mAP50-95(B)"]),
        "results_csv": str(TRAINING_CSV),
        "loss_curves": str(TRAINING_CSV.parent / "loss_curves.png"),
        "validation_curves": str(TRAINING_CSV.parent / "validation_metrics.png"),
    }


def extra_diagnostics(experiment_id, path):
    with open(path) as f:
        rows = json.load(f)
    if experiment_id == "qwen_yolo_crop_sample":
        fallback_count = sum(bool(row.get("used_full_image_fallback")) for row in rows)
        return {
            "full_image_yolo_fallbacks": fallback_count,
            "fallback_rate": fallback_count / len(rows) if rows else 0.0,
            "qwen_proposals": sum(len(row.get("qwen_proposals", [])) for row in rows),
            "crop_refinements": sum(row.get("crop_refinement_count", 0) for row in rows),
        }
    if experiment_id in {
        "yolo_qwen_verify_pre_cascade",
        "yolo_qwen_verify_cascade_sam",
        "yolo_qwen_verify_cascade_balanced_sample",
    }:
        candidates = sum(len(row.get("yolo_candidates", [])) for row in rows)
        final = sum(len(row.get("predictions", [])) for row in rows)
        auto_kept = sum(len(row.get("auto_kept_candidates", [])) for row in rows)
        uncertain = sum(len(row.get("qwen_uncertain_candidates", [])) for row in rows)
        qwen_approved = sum(len(row.get("qwen_approved_candidates", [])) for row in rows)
        return {
            "low_threshold_yolo_candidates": candidates,
            "qwen_verified_detections": final,
            "filtered_detections": candidates - final,
            "filtered_rate": (candidates - final) / candidates if candidates else 0.0,
            "auto_kept_high_confidence": auto_kept,
            "qwen_reviewed_uncertain": uncertain,
            "qwen_approved_uncertain": qwen_approved,
        }
    return {}


def markdown_table(rows):
    lines = [
        "| Experiment | Images | Detections | Precision @ IoU50 | Recall @ IoU50 | F1 @ IoU50 | Hard-neg detection rate | Mean latency |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        metrics = row["metrics"]
        hard_neg = metrics["hard_negative_detection_rate"]
        hard_neg_text = f"{hard_neg:.1%}" if hard_neg is not None else "n/a"
        lines.append(
            f"| {row['label']} | {metrics['images']} | {metrics['detections']} | "
            f"{metrics['precision_iou50']:.3f} | {metrics['recall_iou50']:.3f} | "
            f"{metrics['f1_iou50']:.3f} | {hard_neg_text} | "
            f"{metrics['mean_total_latency_ms']:.1f} ms |"
        )
    return "\n".join(lines)


def main():
    with GT_PATH.open() as f:
        gt_by_id = {row["image_id"]: row for row in json.load(f)}

    summaries = []
    for experiment in EXPERIMENTS:
        path = Path(experiment["path"])
        if not path.exists():
            continue
        summaries.append({
            **experiment,
            "metrics": summarize_predictions(path, gt_by_id),
            "diagnostics": extra_diagnostics(experiment["id"], path),
        })

    training = load_best_training_epoch()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with (OUTPUT_DIR / "results.json").open("w") as f:
        json.dump({"training": training, "experiments": summaries}, f, indent=2)

    with (OUTPUT_DIR / "inference_metrics.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "id", "label", "group", "status", "images", "detections",
            "precision_iou50", "recall_iou50", "f1_iou50",
            "hard_negative_detection_rate", "mean_total_latency_ms", "path",
        ])
        for row in summaries:
            metrics = row["metrics"]
            writer.writerow([
                row["id"], row["label"], row["group"], row["status"],
                metrics["images"], metrics["detections"],
                f"{metrics['precision_iou50']:.6f}",
                f"{metrics['recall_iou50']:.6f}",
                f"{metrics['f1_iou50']:.6f}",
                "" if metrics["hard_negative_detection_rate"] is None else f"{metrics['hard_negative_detection_rate']:.6f}",
                f"{metrics['mean_total_latency_ms']:.3f}",
                row["path"],
            ])

    grouped = {}
    for row in summaries:
        grouped.setdefault(row["group"], []).append(row)
    markdown = [
        "# Advertisement Suppression Experiment Results",
        "",
        "Generated from saved artifacts with `python3 scripts/generate_results_summary.py`.",
        "",
        "## Metric Notes",
        "",
        "- Inference precision, recall, and F1 are dependency-free operating-point metrics computed by greedy box matching at IoU `0.50`. They are not COCO mAP.",
        "- Hard-negative detection rate is the fraction of no-ad useful-signage images with at least one prediction.",
        "- Latency is the sum of each saved stage's mean latency. Compare local and Modal latency cautiously because hardware differs.",
        "- Sample-only and excluded debug runs must not be presented as directly comparable final results.",
        "",
    ]
    if training:
        markdown.extend([
            "## YOLO 1280px Training",
            "",
            f"- Completed epochs: `{training['completed_epochs']}`",
            f"- Best epoch: `{training['best_epoch']}`",
            f"- Validation precision: `{training['precision']:.4f}`",
            f"- Validation recall: `{training['recall']:.4f}`",
            f"- Validation mAP@50: `{training['mAP50']:.4f}`",
            f"- Validation mAP@50-95: `{training['mAP50_95']:.4f}`",
            f"- Loss curves: `{training['loss_curves']}`",
            f"- Validation curves: `{training['validation_curves']}`",
            "",
        ])
    for group in ("Full test-set results", "Exploratory sample results", "Excluded debug runs"):
        rows = grouped.get(group, [])
        if not rows:
            continue
        markdown.extend([f"## {group}", "", markdown_table(rows), ""])
        for row in rows:
            markdown.append(f"- **{row['label']}**: {row['notes']}")
            if row["diagnostics"]:
                markdown.append(f"  Diagnostics: `{json.dumps(row['diagnostics'], sort_keys=True)}`")
        markdown.append("")
    markdown.extend([
        "## Previously Observed Balanced Samples",
        "",
        "- Pre-cascade contact-sheet verifier on a balanced 100-image sample: low-threshold YOLO recall proxy `37.3%`, Qwen-verified recall proxy `19.9%`, hard-negative detection rate reduced from `54.0%` to `22.0%`.",
        "- Qwen-first crop refinement on a 100-image sample: `79.0%` full-image YOLO fallback rate, `95` Qwen proposals across `64` images, and `26` crop refinements across `21` images.",
        "",
    ])
    (OUTPUT_DIR / "RESULTS.md").write_text("\n".join(markdown))
    print(f"Wrote {OUTPUT_DIR / 'RESULTS.md'}")
    print(f"Wrote {OUTPUT_DIR / 'inference_metrics.csv'}")
    print(f"Wrote {OUTPUT_DIR / 'results.json'}")


if __name__ == "__main__":
    main()
