import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
SOURCE_MODEL = REPO / "lab08" / "project" / "results" / "baseline.pt"
SOURCE_METRICS = REPO / "lab08" / "project" / "results" / "metrics.json"
SOURCE_MANIFEST = REPO / "lab08" / "project" / "results" / "data_manifest.json"
MODEL_PATH = ROOT / "model" / "fashion_cnn_v1.pt"
CARD_PATH = ROOT / "model" / "model_card.json"
REFERENCE_PATH = ROOT / "model" / "reference_stats.npz"
FIXTURE_PATH = ROOT / "tests" / "fixtures" / "regression_1000.npz"
DEFAULT_RAW = [
    REPO / "lab08" / "project" / "data" / "FashionMNIST" / "raw",
    REPO / "lab08" / "data" / "FashionMNIST" / "raw",
    REPO / "lab09" / "data" / "FashionMNIST" / "raw",
]
CLASSES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
           "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]
SEED = 42
N_FIXTURE = 1000
N_REFERENCE = 5000


def read_idx(path, offset):
    with gzip.open(path, "rb") as f:
        return np.frombuffer(f.read(), dtype=np.uint8, offset=offset)


def load_split(raw_dir, prefix):
    x = read_idx(raw_dir / f"{prefix}-images-idx3-ubyte.gz", 16).reshape(-1, 28, 28)
    y = read_idx(raw_dir / f"{prefix}-labels-idx1-ubyte.gz", 8).astype(np.int64)
    return x, y


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def find_raw(explicit):
    candidates = [Path(explicit)] if explicit else DEFAULT_RAW
    for c in candidates:
        if (c / "t10k-images-idx3-ubyte.gz").exists() and (c / "train-images-idx3-ubyte.gz").exists():
            return c
    raise FileNotFoundError("Fashion-MNIST raw .gz files not found; run lab08 first or pass --raw-dir")


def write_card():
    metrics = json.loads(SOURCE_METRICS.read_text(encoding="utf-8"))
    manifest = json.loads(SOURCE_MANIFEST.read_text(encoding="utf-8"))
    mean = float(manifest["norm_mean_train_only"])
    std = float(manifest["norm_std_train_only"])
    card = {
        "name": "fashion-cnn",
        "version": "1.0.0",
        "artifact": "model/fashion_cnn_v1.pt",
        "artifact_sha256": sha256_file(MODEL_PATH),
        "source": "lab08/project/results/baseline.pt",
        "architecture": "Conv(1->16,3x3)-ReLU-MaxPool-Conv(16->32,3x3)-ReLU-MaxPool-Linear(1568->10)",
        "framework": "pytorch state_dict",
        "params": int(metrics["params"]),
        "size_mb": float(metrics["size_mb"]),
        "lab8_test_accuracy": round(float(metrics["test_accuracy"]) / 100.0, 4),
        "lab8_test_macro_f1": float(metrics["test_macro_f1"]),
        "preprocessing": {
            "mean": mean,
            "std": std,
            "formula": "x_norm = (pixel / 255 - mean) / std",
            "fitted_on": "training split only (lab08 data pipeline)",
        },
        "input_schema": {
            "field": "image",
            "shape": [28, 28],
            "dtype": "float32",
            "channels": "grayscale (1 channel)",
            "valid_range": [(0.0 - mean) / std, (1.0 - mean) / std],
        },
        "output_schema": {
            "probabilities": "list of 10 float32 values that sum to 1 (softmax)",
            "classes": CLASSES,
        },
    }
    CARD_PATH.write_text(json.dumps(card, indent=2), encoding="utf-8")
    return card


def build(raw_dir):
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not MODEL_PATH.exists() or sha256_file(MODEL_PATH) != sha256_file(SOURCE_MODEL):
        MODEL_PATH.write_bytes(SOURCE_MODEL.read_bytes())
    card = write_card()
    mean, std = card["preprocessing"]["mean"], card["preprocessing"]["std"]

    x_test, y_test = load_split(raw_dir, "t10k")
    rng = np.random.default_rng(SEED)
    idx = np.sort(rng.choice(len(x_test), N_FIXTURE, replace=False))
    FIXTURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(FIXTURE_PATH, images=x_test[idx], labels=y_test[idx], indices=idx)

    x_train, _ = load_split(raw_dir, "train")
    ref_idx = np.sort(rng.choice(len(x_train), N_REFERENCE, replace=False))
    x = ((x_train[ref_idx].astype(np.float32) / 255.0 - mean) / std).reshape(-1, 784)
    ink = (0.5 - mean) / std
    np.savez_compressed(
        REFERENCE_PATH,
        mean_intensity=x.mean(axis=1),
        std_intensity=x.std(axis=1),
        ink_fraction=(x > ink).mean(axis=1),
        indices=ref_idx,
    )
    print(f"model card: {CARD_PATH}")
    print(f"regression fixture: {FIXTURE_PATH} ({N_FIXTURE} images)")
    print(f"drift reference: {REFERENCE_PATH} ({N_REFERENCE} training images)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", default=None)
    args = parser.parse_args()
    build(find_raw(args.raw_dir))
