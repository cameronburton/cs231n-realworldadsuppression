import csv
import json
from pathlib import Path


OUTPUT_DIR = Path("outputs/report_tables")
TEST_GT_PATH = Path("data/splits/test.json")

EXPERIMENTS = [
    {
        "id": "yolo_640",
        "label": "YOLOv8s 640px",
        "path": "outputs/yolo_none_blur_640_old/predictions.json",
        "group": "Final test experiments",
        "include": True,
    },
    {
        "id": "yolo_640_sam2",
        "label": "YOLOv8s 640px + SAM2",
        "path": "outputs/yolo_sam_blur/predictions.json",
        "group": "Final test experiments",
        "include": True,
    },
    {
        "id": "qwen_zero_shot",
        "label": "Qwen2.5-VL zero-shot",
        "path": "outputs/qwen_none_blur/predictions.json",
        "group": "Final test experiments",
        "include": True,
    },
    {
        "id": "yolo_1280",
        "label": "YOLOv8s 1280px",
        "path": "outputs/yolo_none_blur/predictions.json",
        "group": "Final test experiments",
        "include": True,
    },
    {
        "id": "yolo_1280_sam2",
        "label": "YOLOv8s 1280px + SAM2",
        "path": "outputs/yolo_1280_sam2_blur/predictions.json",
        "group": "Final test experiments",
        "include": True,
    },
    {
        "id": "yolo_qwen_sam2",
        "label": "YOLO1280 -> Qwen verifier -> SAM2",
        "path": "outputs/yolo_qwen_verify_sam2_blur/predictions.json",
        "group": "Final test experiments",
        "include": True,
    },
    {
        "id": "qwen_yolo_crop_sample",
        "label": "Qwen proposer -> YOLO crop refinement",
        "path": "outputs/qwen_yolo_none_blur/predictions.json",
        "group": "Exploratory samples",
        "include": True,
    },
    {
        "id": "yolo_qwen_balanced100",
        "label": "YOLO1280 -> Qwen verifier, balanced 100",
        "path": "outputs/yolo_qwen_verify_cascade_balanced100/predictions.json",
        "group": "Exploratory samples",
        "include": True,
    },
    {
        "id": "commuter_best_qualitative",
        "label": "NYC commuter qualitative, best pipeline",
        "path": "outputs/yolo_qwen_verify_sam2_blur_commuter/predictions.json",
        "group": "Qualitative domain-shift run",
        "include": False,
    },
    {
        "id": "qwen_fixed_debug",
        "label": "Qwen fixed-coordinate debug",
        "path": "outputs/qwen_none_blur_fixed/predictions.json",
        "group": "Excluded debug runs",
        "include": False,
    },
    {
        "id": "qwen_v2_debug",
        "label": "Qwen v2 coordinate-debug",
        "path": "outputs/qwen_v2_none_blur/predictions.json",
        "group": "Excluded debug runs",
        "include": False,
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
    matched_ious = []
    for prediction in sorted(predictions, key=lambda item: item.get("conf", 1.0), reverse=True):
        scores = [
            box_iou(prediction["box"], target) if index not in matched else -1.0
            for index, target in enumerate(targets)
        ]
        if scores and max(scores) >= threshold:
            best_index = max(range(len(scores)), key=lambda index: scores[index])
            matched.add(best_index)
            true_positives += 1
            matched_ious.append(scores[best_index])
    return true_positives, len(predictions) - true_positives, len(targets) - len(matched), matched_ious


def average_precision_at_iou(rows, gt_by_id, threshold):
    total_targets = sum(len(gt_by_id.get(row["image_id"], {}).get("boxes", [])) for row in rows)
    if total_targets == 0:
        return 0.0

    detections = []
    for row in rows:
        for detection in row.get("predictions", []):
            detections.append({
                "image_id": row["image_id"],
                "box": detection["box"],
                "conf": float(detection.get("conf", 1.0)),
            })
    detections.sort(key=lambda detection: detection["conf"], reverse=True)

    matched_by_image = {image_id: set() for image_id in gt_by_id}
    tp_flags, fp_flags = [], []
    for detection in detections:
        image_id = detection["image_id"]
        targets = gt_by_id.get(image_id, {}).get("boxes", [])
        matched = matched_by_image.setdefault(image_id, set())
        scores = [
            box_iou(detection["box"], target) if index not in matched else -1.0
            for index, target in enumerate(targets)
        ]
        if scores and max(scores) >= threshold:
            best_index = max(range(len(scores)), key=lambda index: scores[index])
            matched.add(best_index)
            tp_flags.append(1)
            fp_flags.append(0)
        else:
            tp_flags.append(0)
            fp_flags.append(1)

    if not tp_flags:
        return 0.0

    precisions, recalls = [], []
    cum_tp = cum_fp = 0
    for tp, fp in zip(tp_flags, fp_flags):
        cum_tp += tp
        cum_fp += fp
        precisions.append(cum_tp / (cum_tp + cum_fp))
        recalls.append(cum_tp / total_targets)

    # COCO-style interpolation over 101 recall thresholds.
    ap = 0.0
    for recall_threshold in [i / 100 for i in range(101)]:
        precision = max(
            (p for p, r in zip(precisions, recalls) if r >= recall_threshold),
            default=0.0,
        )
        ap += precision / 101
    return ap


def average_precision_summary(rows, gt_by_id):
    thresholds = [round(0.50 + 0.05 * index, 2) for index in range(10)]
    ap_by_threshold = {
        threshold: average_precision_at_iou(rows, gt_by_id, threshold)
        for threshold in thresholds
    }
    return {
        "map_50_95": sum(ap_by_threshold.values()) / len(ap_by_threshold),
        "ap50": ap_by_threshold[0.50],
        "ap75": ap_by_threshold[0.75],
    }


def summarize_experiment(experiment, gt_by_id):
    rows = json.loads(Path(experiment["path"]).read_text())
    tp = fp = fn = 0
    matched_ious = []
    image_tp = image_fp = image_tn = image_fn = 0
    hard_negative_total = hard_negative_detected = 0
    stage_timings = {}

    for row in rows:
        gt = gt_by_id.get(row["image_id"], {"boxes": [], "has_ad": False, "is_hard_neg": False})
        detections = row.get("predictions", [])
        image_has_ad = bool(gt.get("boxes", []))
        image_has_detection = bool(detections)

        if image_has_ad and image_has_detection:
            image_tp += 1
        elif not image_has_ad and image_has_detection:
            image_fp += 1
        elif not image_has_ad and not image_has_detection:
            image_tn += 1
        else:
            image_fn += 1

        if gt.get("is_hard_neg"):
            hard_negative_total += 1
            hard_negative_detected += image_has_detection

        row_tp, row_fp, row_fn, row_ious = match_predictions(detections, gt.get("boxes", []))
        tp += row_tp
        fp += row_fp
        fn += row_fn
        matched_ious.extend(row_ious)

        for stage, values in row.get("timings", {}).items():
            stage_timings.setdefault(stage, []).append(float(values.get("mean_ms", 0.0)))

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    image_accuracy = (image_tp + image_tn) / len(rows) if rows else 0.0
    image_precision = image_tp / (image_tp + image_fp) if image_tp + image_fp else 0.0
    image_recall = image_tp / (image_tp + image_fn) if image_tp + image_fn else 0.0
    mean_stage_timings = {
        stage: sum(times) / len(times)
        for stage, times in stage_timings.items()
    }
    ap_summary = average_precision_summary(rows, gt_by_id)

    return {
        "id": experiment["id"],
        "label": experiment["label"],
        "group": experiment["group"],
        "include": experiment["include"],
        "images": len(rows),
        "detections": sum(len(row.get("predictions", [])) for row in rows),
        "object_tp": tp,
        "object_fp": fp,
        "object_fn": fn,
        "object_precision_iou50": precision,
        "object_recall_iou50": recall,
        "object_f1_iou50": f1,
        **ap_summary,
        "mean_matched_iou": sum(matched_ious) / len(matched_ious) if matched_ious else 0.0,
        "image_tp": image_tp,
        "image_fp": image_fp,
        "image_tn": image_tn,
        "image_fn": image_fn,
        "image_accuracy": image_accuracy,
        "image_precision": image_precision,
        "image_recall": image_recall,
        "hard_negative_detected": hard_negative_detected,
        "hard_negative_total": hard_negative_total,
        "hard_negative_rate": hard_negative_detected / hard_negative_total if hard_negative_total else None,
        "mean_stage_latency_ms": mean_stage_timings,
        "mean_total_latency_ms": sum(mean_stage_timings.values()),
    }


def write_csv(path, rows, fieldnames):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fieldnames})


def fmt(value, digits=3):
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def final_table(rows):
    lines = [
        "| Experiment | Detections | mAP50-95 | AP50 | AP75 | Precision @ IoU50 | Recall @ IoU50 | F1 @ IoU50 | Mean matched IoU | Hard-neg FP rate | Total latency |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        hard_neg = row["hard_negative_rate"]
        hard_neg_text = "n/a" if hard_neg is None else f"{hard_neg:.1%}"
        lines.append(
            f"| {row['label']} | {row['detections']} | "
            f"{row['map_50_95']:.3f} | {row['ap50']:.3f} | {row['ap75']:.3f} | "
            f"{row['object_precision_iou50']:.3f} | {row['object_recall_iou50']:.3f} | "
            f"{row['object_f1_iou50']:.3f} | {row['mean_matched_iou']:.3f} | "
            f"{hard_neg_text} | {row['mean_total_latency_ms']:.1f} ms |"
        )
    return "\n".join(lines)


def confusion_matrix_markdown(row):
    return "\n".join([
        f"### {row['label']}",
        "",
        "| Ground truth / Prediction | Prediction: ad detected | Prediction: no ad detected |",
        "|---|---:|---:|",
        f"| Ground truth: ad present | {row['image_tp']} | {row['image_fn']} |",
        f"| Ground truth: no ad | {row['image_fp']} | {row['image_tn']} |",
        "",
        f"- Image-level accuracy: `{row['image_accuracy']:.3f}`",
        f"- Image-level precision: `{row['image_precision']:.3f}`",
        f"- Image-level recall: `{row['image_recall']:.3f}`",
        "",
    ])


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    gt_rows = json.loads(TEST_GT_PATH.read_text())
    gt_by_id = {row["image_id"]: row for row in gt_rows}

    summaries = []
    for experiment in EXPERIMENTS:
        path = Path(experiment["path"])
        if path.exists():
            summaries.append(summarize_experiment(experiment, gt_by_id))

    included = [row for row in summaries if row["include"] and row["group"] == "Final test experiments"]
    exploratory = [row for row in summaries if row["include"] and row["group"] != "Final test experiments"]
    excluded = [row for row in summaries if not row["include"]]

    metric_fields = [
        "id", "label", "group", "include", "images", "detections",
        "object_tp", "object_fp", "object_fn",
        "map_50_95", "ap50", "ap75",
        "object_precision_iou50", "object_recall_iou50", "object_f1_iou50",
        "mean_matched_iou",
        "image_tp", "image_fp", "image_tn", "image_fn",
        "image_accuracy", "image_precision", "image_recall",
        "hard_negative_detected", "hard_negative_total", "hard_negative_rate",
        "mean_total_latency_ms",
    ]
    write_csv(OUTPUT_DIR / "experiment_metrics.csv", summaries, metric_fields)
    write_csv(
        OUTPUT_DIR / "image_level_confusion_matrices.csv",
        summaries,
        ["id", "label", "image_tp", "image_fp", "image_tn", "image_fn", "image_accuracy", "image_precision", "image_recall"],
    )
    write_csv(
        OUTPUT_DIR / "object_detection_counts.csv",
        summaries,
        ["id", "label", "object_tp", "object_fp", "object_fn", "map_50_95", "ap50", "ap75", "object_precision_iou50", "object_recall_iou50", "object_f1_iou50", "mean_matched_iou"],
    )

    markdown = [
        "# Report Tables",
        "",
        "Generated with `python3 scripts/generate_report_tables.py`.",
        "",
        "## Notes",
        "",
        "- Object-level TP/FP/FN use greedy matching at IoU `0.50`.",
        "- mAP50-95, AP50, and AP75 are dependency-free one-class AP estimates computed from ranked saved predictions.",
        "- Mean matched IoU is the average IoU for matched true-positive boxes only.",
        "- The confusion matrices are image-level: whether an image contains at least one ad and whether the model produced at least one detection.",
        "- Object detection does not have meaningful object-level true negatives, so the matrix below is not a box-level confusion matrix.",
        "",
        "## Final Test Experiments",
        "",
        final_table(included),
        "",
        "## Image-Level Confusion Matrices",
        "",
    ]
    for row in included:
        markdown.append(confusion_matrix_markdown(row))

    if exploratory:
        markdown.extend([
            "## Exploratory / Sample Runs",
            "",
            final_table(exploratory),
            "",
        ])
    if excluded:
        markdown.extend([
            "## Excluded Or Qualitative-Only Runs",
            "",
            "| Experiment | Images | Detections | Why excluded / caveat |",
            "|---|---:|---:|---|",
        ])
        caveats = {
            "commuter_best_qualitative": "Unlabeled NYC commuter set; use for qualitative domain-shift examples only.",
            "qwen_fixed_debug": "Coordinate debug run with invalid localization.",
            "qwen_v2_debug": "Coordinate/parsing debug run.",
        }
        for row in excluded:
            markdown.append(f"| {row['label']} | {row['images']} | {row['detections']} | {caveats.get(row['id'], 'Excluded from final comparison.')} |")
        markdown.append("")

    (OUTPUT_DIR / "REPORT_TABLES.md").write_text("\n".join(markdown))
    print(f"Wrote {OUTPUT_DIR / 'REPORT_TABLES.md'}")
    print(f"Wrote {OUTPUT_DIR / 'experiment_metrics.csv'}")
    print(f"Wrote {OUTPUT_DIR / 'image_level_confusion_matrices.csv'}")
    print(f"Wrote {OUTPUT_DIR / 'object_detection_counts.csv'}")


if __name__ == "__main__":
    main()
