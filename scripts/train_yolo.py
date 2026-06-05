import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.yolo_detector import YOLODetector

detector = YOLODetector(cfg_path="configs/yolo.yaml")
detector.train()
