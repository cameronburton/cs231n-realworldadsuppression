import sys, json, argparse
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from omegaconf import OmegaConf
from tqdm import tqdm

from src.pipeline.image_pipeline import ImagePipeline
from src.utils.io import load_image, save_image, load_json, save_json
from src.visualization.make_side_by_side import make_side_by_side
from src.utils.logging import get_logger

log = get_logger(__name__)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--proposer",   choices=["yolo", "qwen", "qwen_yolo"], default="yolo")
    p.add_argument("--segmenter",  choices=["none", "sam"],  default="none")
    p.add_argument("--suppression",choices=["blur","pixelate","solid","texture"], default="blur")
    p.add_argument("--split",      choices=["train","val","test"], default="test")
    p.add_argument("--weights",    type=str, default=None,
                   help="Path to YOLO best.pt (overrides config)")
    p.add_argument("--max-images", type=int, default=None,
                   help="Cap number of images (useful for quick tests)")
    return p.parse_args()


def main():
    args = parse_args()

   
    name = f"{args.proposer}_{args.segmenter}_{args.suppression}"
    out_dir = Path(f"outputs/{name}")
    (out_dir / "suppressed").mkdir(parents=True, exist_ok=True)
    (out_dir / "side_by_side").mkdir(parents=True, exist_ok=True)

    
    cfg = OmegaConf.load("configs/pipeline.yaml")
    OmegaConf.update(cfg, "proposer",   args.proposer)
    OmegaConf.update(cfg, "segmenter",  args.segmenter)
    OmegaConf.update(cfg, "suppression", args.suppression)

    
    if args.weights:
        yolo_cfg = OmegaConf.load(cfg.yolo_cfg)
        OmegaConf.update(yolo_cfg, "model", args.weights)
        tmp_cfg_path = out_dir / "yolo_cfg_override.yaml"
        OmegaConf.save(yolo_cfg, tmp_cfg_path)
        OmegaConf.update(cfg, "yolo_cfg", str(tmp_cfg_path))

    tmp_pipeline_cfg = out_dir / "pipeline_cfg.yaml"
    OmegaConf.save(cfg, tmp_pipeline_cfg)

    pipeline = ImagePipeline(cfg_path=str(tmp_pipeline_cfg))

    records = load_json(f"data/splits/{args.split}.json")
    if args.max_images:
        records = records[:args.max_images]

    all_preds = []
    for r in tqdm(records, desc=f"Running {name}"):
        image = load_image(r["image_path"])
        result = pipeline.run(image)

        save_image(result.suppressed, str(out_dir / "suppressed" / f"{r['image_id']}.jpg"))
        save_image(make_side_by_side(image, result),
                   str(out_dir / "side_by_side" / f"{r['image_id']}.jpg"))

        all_preds.append({
            "image_id": r["image_id"],
            "predictions": result.boxes,
            "timings": result.timings,
            "qwen_proposals": result.qwen_proposals,
            "qwen_raw_response": result.qwen_raw_response,
            "qwen_diagnostics": result.qwen_diagnostics,
            "used_full_image_fallback": result.used_full_image_fallback,
        })

    save_json(all_preds, str(out_dir / "predictions.json"))
    log.info(f"Done. Results saved to {out_dir}")


if __name__ == "__main__":
    main()
