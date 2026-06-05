# scripts/fix_qwen_coords.py
import json, math, cv2

def qwen_resize_scale(orig_h, orig_w, min_pixels=256*28*28, max_pixels=1280*28*28, factor=28):
    def floor_f(n, f): return math.floor(n / f) * f
    def ceil_f(n, f):  return math.ceil(n / f) * f
    def round_f(n, f): return round(n / f) * f

    h = max(factor, round_f(orig_h, factor))
    w = max(factor, round_f(orig_w, factor))
    if h * w > max_pixels:
        beta = math.sqrt((orig_h * orig_w) / max_pixels)
        h = floor_f(orig_h / beta, factor)
        w = floor_f(orig_w / beta, factor)
    elif h * w < min_pixels:
        beta = math.sqrt(min_pixels / (orig_h * orig_w))
        h = ceil_f(orig_h * beta, factor)
        w = ceil_f(orig_w * beta, factor)
    return orig_h / h, orig_w / w   # scale_y, scale_x

preds = json.load(open("outputs/qwen_none_blur/predictions.json"))
updated, skipped = [], 0

for p in preds:
    if not p["predictions"]:
        updated.append(p)
        continue
    img = cv2.imread(f"data/yolo_dataset/images/test/{p['image_id']}.jpg")
    if img is None:
        skipped += 1
        updated.append(p)
        continue
    h, w = img.shape[:2]
    sy, sx = qwen_resize_scale(h, w)
    scaled = [
        {"box": [b["box"][0]*sx, b["box"][1]*sy, b["box"][2]*sx, b["box"][3]*sy],
         "conf": b["conf"], "class_id": b["class_id"]}
        for b in p["predictions"]
    ]
    updated.append({**p, "predictions": scaled})

json.dump(updated, open("outputs/qwen_none_blur/predictions.json", "w"))
print(f"Rescaled {len(updated)} records, skipped {skipped}")
