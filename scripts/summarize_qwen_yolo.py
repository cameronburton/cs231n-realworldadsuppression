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


def coverage_rate(rows, gt_by_id, threshold):
    covered, total = 0, 0
    for row in rows:
        proposals = [proposal["box"] for proposal in row.get("qwen_proposals", [])]
        for gt_box in gt_by_id.get(row["image_id"], {}).get("boxes", []):
            total += 1
            if any(box_iou(proposal, gt_box) >= threshold for proposal in proposals):
                covered += 1
    return covered, total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="outputs/qwen_yolo_none_blur")
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    parser.add_argument("--show-raw", type=int, default=0, help="Print the first N raw Qwen responses.")
    args = parser.parse_args()

    with open(f"{args.results_dir}/predictions.json") as f:
        rows = json.load(f)
    with open(f"data/splits/{args.split}.json") as f:
        gt_by_id = {row["image_id"]: row for row in json.load(f)}

    fallback_count = sum(bool(row.get("used_full_image_fallback")) for row in rows)
    proposals = sum(len(row.get("qwen_proposals", [])) for row in rows)
    proposal_images = sum(bool(row.get("qwen_proposals")) for row in rows)
    crop_refinements = sum(row.get("crop_refinement_count", 0) for row in rows)
    crop_refinement_images = sum(row.get("crop_refinement_count", 0) > 0 for row in rows)
    parse_modes = Counter(row.get("qwen_diagnostics", {}).get("parse_mode", "missing") for row in rows)
    rejected = Counter()
    for row in rows:
        rejected.update(row.get("qwen_diagnostics", {}).get("rejected", {}))

    print(f"images: {len(rows)}")
    print(f"fallbacks: {fallback_count}/{len(rows)} ({fallback_count / len(rows):.1%})" if rows else "fallbacks: 0/0")
    print(f"qwen proposals: {proposals} across {proposal_images} images")
    print(f"crop refinements: {crop_refinements} across {crop_refinement_images} images")
    print(f"parse modes: {dict(parse_modes)}")
    print(f"rejected candidates: {dict(rejected)}")
    for threshold in (0.25, 0.50):
        covered, total = coverage_rate(rows, gt_by_id, threshold)
        print(f"proposal coverage @ IoU {threshold:.2f}: {covered}/{total} ({covered / total:.1%})" if total else f"proposal coverage @ IoU {threshold:.2f}: 0/0")

    for row in rows[:args.show_raw]:
        print(f"\n[{row['image_id']}]")
        print(row.get("qwen_raw_response", "<missing>"))


if __name__ == "__main__":
    main()
