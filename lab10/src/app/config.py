import json
import os
from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def resolve(path):
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


@lru_cache(maxsize=None)
def _load(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_config():
    return _load(str(resolve(os.environ.get("LAB10_CONFIG", "config.yaml"))))


def load_model_card():
    cfg = load_config()
    with open(resolve(cfg["model"]["card"]), "r", encoding="utf-8") as f:
        return json.load(f)


def regression_threshold():
    reg = load_config()["regression"]
    return float(reg["lab8_accuracy"]) - float(reg["margin"])
