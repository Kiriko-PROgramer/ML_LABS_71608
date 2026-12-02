import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent if HERE.name.lower() == "src" else HERE
CONFIG_PATH = PROJECT / "config.yaml"
RESULTS = PROJECT / "results"

CLASSES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
]


def load_config(path=CONFIG_PATH):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def sha256_tensor(t):
    return hashlib.sha256(t.contiguous().cpu().numpy().tobytes()).hexdigest()


def load_raw(data_dir):
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    train = datasets.FashionMNIST(data_dir, train=True, download=True)
    test = datasets.FashionMNIST(data_dir, train=False, download=True)
    return train.data.clone(), train.targets.clone(), test.data.clone(), test.targets.clone()


def validate(images, labels, name):
    report = {"split": name, "n_samples": int(images.shape[0])}
    report["shape_ok"] = bool(images.ndim == 3 and tuple(images.shape[1:]) == (28, 28))
    report["dtype_ok"] = bool(images.dtype == torch.uint8)
    report["label_range_ok"] = bool(labels.min().item() >= 0 and labels.max().item() <= 9)
    report["n_labels_match"] = bool(labels.shape[0] == images.shape[0])
    report["pixel_min"] = int(images.min().item())
    report["pixel_max"] = int(images.max().item())
    counts = torch.bincount(labels, minlength=10).tolist()
    report["class_counts"] = {CLASSES[i]: int(c) for i, c in enumerate(counts)}
    report["class_imbalance_ratio"] = float(max(counts) / max(1, min(counts)))
    hashes = {hashlib.md5(img.numpy().tobytes()).hexdigest() for img in images}
    report["exact_duplicate_images"] = int(images.shape[0] - len(hashes))
    report["all_checks_passed"] = bool(
        report["shape_ok"] and report["dtype_ok"] and report["label_range_ok"] and report["n_labels_match"]
    )
    if not report["all_checks_passed"]:
        raise ValueError(f"Data validation failed for {name}: {report}")
    return report


def split_indices(n, val_size, seed):
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n, generator=g)
    return perm[val_size:], perm[:val_size]


def compute_norm_stats(train_images):
    x = train_images.float() / 255.0
    return float(x.mean().item()), float(x.std().item())


class NormalizedImageDataset(Dataset):

    def __init__(self, images, labels, mean, std):
        self.images = images
        self.labels = labels
        self.mean = mean
        self.std = std

    def __len__(self):
        return self.images.shape[0]

    def __getitem__(self, idx):
        x = (self.images[idx].float().div(255.0) - self.mean) / self.std
        return x.unsqueeze(0), int(self.labels[idx])


def build_datasets(cfg=None):
    cfg = cfg or load_config()
    data_dir = PROJECT / cfg["data"]["dir"]
    seed = int(cfg["seed"])
    tr_x, tr_y, te_x, te_y = load_raw(data_dir)

    validation_reports = [validate(tr_x, tr_y, "official_train"), validate(te_x, te_y, "official_test")]

    train_idx, val_idx = split_indices(tr_x.shape[0], int(cfg["data"]["val_size"]), seed)
    x_train, y_train = tr_x[train_idx], tr_y[train_idx]
    x_val, y_val = tr_x[val_idx], tr_y[val_idx]

    mean, std = compute_norm_stats(x_train)

    train_set = NormalizedImageDataset(x_train, y_train, mean, std)
    val_set = NormalizedImageDataset(x_val, y_val, mean, std)
    test_set = NormalizedImageDataset(te_x, te_y, mean, std)

    manifest = {
        "seed": seed,
        "n_train": len(train_set),
        "n_val": len(val_set),
        "n_test": len(test_set),
        "norm_mean_train_only": mean,
        "norm_std_train_only": std,
        "train_index_hash": sha256_tensor(train_idx),
        "val_index_hash": sha256_tensor(val_idx),
        "test_images_sha256": sha256_tensor(te_x),
        "test_labels_sha256": sha256_tensor(te_y),
        "validation": validation_reports,
    }
    return train_set, val_set, test_set, manifest


def build_loaders(cfg=None):
    cfg = cfg or load_config()
    train_set, val_set, test_set, manifest = build_datasets(cfg)
    g = torch.Generator().manual_seed(int(cfg["seed"]))
    nw = int(cfg["train"].get("num_workers", 0))
    train_loader = DataLoader(train_set, batch_size=int(cfg["train"]["batch_size"]), shuffle=True,
                              num_workers=nw, generator=g)
    val_loader = DataLoader(val_set, batch_size=int(cfg["train"]["eval_batch_size"]), shuffle=False, num_workers=nw)
    test_loader = DataLoader(test_set, batch_size=int(cfg["train"]["eval_batch_size"]), shuffle=False, num_workers=nw)
    return train_loader, val_loader, test_loader, manifest


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    _, _, _, manifest = build_datasets()
    out = RESULTS / "data_manifest.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(json.dumps({k: v for k, v in manifest.items() if k != "validation"}, indent=2))
    print(f"Manifest written to {out}")


if __name__ == "__main__":
    np.random.seed(42)
    main()
