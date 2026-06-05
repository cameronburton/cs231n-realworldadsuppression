from omegaconf import OmegaConf
from pathlib import Path

def load_config(path: str):
    return OmegaConf.load(path)

def merge_config(*paths: str):
    configs = [OmegaConf.load(p) for p in paths]
    return OmegaConf.merge(*configs)

def get_project_root():
    return Path(__file__).parent.parent.parent