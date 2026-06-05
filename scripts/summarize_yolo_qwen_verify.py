import argparse
import json
from collections import Counter


def box_iou(left, right):
    x1, y1 = max(left[0], right[0]), max(left[1], right[1])
    x2, y2 = min(left[2], right[2]), min(left[3], right[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    left_area = max(0.0, left[2] - left[0]) * max(0.0, left[3] - left[1])
    right_area = max(0.0, right[2] - right[0]) * max(0.0, right[3] - right[1])
    union = left_area + right_area - intersection
    return intersection / union if union else 0.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="outputs/yolo_qwen_verify_none_blur")
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    parser.add_argument("--show-raw", type=int, default=0)
    args = parser.parse_args()

    with open(f"{args.results_dir}/predictions.json") as f:
        rows = json.load(f)
    with open(f"data/splits/{args.split}.json") as f:
        gt_by_id = {row["image_id"]: row for row in json.load(f)}

    candidates = sum(len(row.get("yolo_candidates", [])) for row in rows)
    verified = sum(len(row.get("predictions", [])) for row in rows)
    auto_kept = sum(len(row.get("auto_kept_candidates", [])) for row in rows)
    uncertain = sum(len(row.get("qwen_uncertain_candidates", [])) for row in rows)
    qwen_approved = sum(len(row.get("qwen_approved_candidates", [])) for row in rows)
    candidate_images = sum(bool(row.get("yolo_candidates")) for row in rows)
    verified_images = sum(bool(row.get("predictions")) for row in rows)
    modes = Counter(row.get("qwen_diagnostics", {}).get("parse_mode", "missing") for row in rows)

    print(f"images: {len(rows)}")
    print(f"yolo candidates: {candidates} across {candidate_images} images")
    print(f"qwen-verified detections: {verified} across {verified_images} images")
    print(f"auto-kept high-confidence detections: {auto_kept}")
    print(f"qwen-reviewed uncertain detections: {uncertain}")
    print(f"qwen-approved uncertain detections: {qwen_approved}")
    print(f"filtered detections: {candidates - verified} ({(candidates - verified) / candidates:.1%})" if candidates else "filtered detections: 0")
    print(f"parse modes: {dict(modes)}")
    for label, field in (("yolo candidate", "yolo_candidates"), ("qwen-verified", "predictions")):
        covered, total = 0, 0
        hard_neg_images, hard_neg_with_detections = 0, 0
        for row in rows:
            gt = gt_by_id.get(row["image_id"], {})
            detections = row.get(field, [])
            for gt_box in gt.get("boxes", []):
                total += 1
                if any(box_iou(det["box"], gt_box) >= 0.5 for det in detections):
                    covered += 1
            if gt.get("is_hard_neg"):
                hard_neg_images += 1
                hard_neg_with_detections += bool(detections)
        print(f"{label} recall proxy @ IoU 0.50: {covered}/{total} ({covered / total:.1%})" if total else f"{label} recall proxy @ IoU 0.50: 0/0")
        print(f"{label} hard-neg detections: {hard_neg_with_detections}/{hard_neg_images} ({hard_neg_with_detections / hard_neg_images:.1%})" if hard_neg_images else f"{label} hard-neg detections: 0/0")
    for row in rows[:args.show_raw]:
        print(f"\n[{row['image_id']}]")
        print("YOLO candidates:", row.get("yolo_candidates", []))
        print("Qwen:", row.get("qwen_raw_response", "<missing>"))


if __name__ == "__main__":
    main()
