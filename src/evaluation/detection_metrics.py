import torch
from torchmetrics.detection import MeanAveragePrecision


def compute_detection_metrics(
    preds: list[list[dict]],
    targets: list[list[dict]],
) -> dict:
    
    metric = MeanAveragePrecision(iou_type="bbox", class_metrics=False)

    tm_preds, tm_targets = [], []
    for img_preds, img_targets in zip(preds, targets):
        tm_preds.append({
            "boxes":  torch.tensor([d["box"] for d in img_preds], dtype=torch.float32).reshape(-1, 4),
            "scores": torch.tensor([d["conf"] for d in img_preds], dtype=torch.float32),
            "labels": torch.tensor([d["class_id"] for d in img_preds], dtype=torch.int64),
        })
        tm_targets.append({
            "boxes":  torch.tensor([d["box"] for d in img_targets], dtype=torch.float32).reshape(-1, 4),
            "labels": torch.tensor([d["class_id"] for d in img_targets], dtype=torch.int64),
        })

    metric.update(tm_preds, tm_targets)
    result = metric.compute()

    return {
        "mAP":    float(result["map"]),
        "AP50":   float(result["map_50"]),
        "AP75":   float(result["map_75"]),
        "recall": float(result.get("mar_100", 0)),
    }
