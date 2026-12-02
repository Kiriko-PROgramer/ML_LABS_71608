import json
import platform
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import data_pipeline as dp

RESULTS = dp.RESULTS


class Lab3CNN(nn.Module):

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, 10),
        )

    def forward(self, x):
        return self.net(x)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def evaluate(model, loader):
    model.eval()
    preds, labels = [], []
    total_loss, total = 0.0, 0
    with torch.inference_mode():
        for x, y in loader:
            logits = model(x)
            total_loss += F.cross_entropy(logits, y, reduction="sum").item()
            preds.append(logits.argmax(1))
            labels.append(y)
            total += y.size(0)
    preds = torch.cat(preds).numpy()
    labels = torch.cat(labels).numpy()
    acc = 100.0 * float((preds == labels).mean())
    return total_loss / total, acc, preds, labels


def latency_ms(model, runs=200, warmup=30):
    model.eval()
    x = torch.randn(1, 1, 28, 28)
    prev = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.inference_mode():
            for _ in range(warmup):
                model(x)
            times = []
            for _ in range(runs):
                t0 = time.perf_counter()
                model(x)
                times.append((time.perf_counter() - t0) * 1000.0)
    finally:
        torch.set_num_threads(prev)
    return float(np.median(times))


def main():
    cfg = dp.load_config()
    seed = int(cfg["seed"])
    seed_everything(seed)
    RESULTS.mkdir(parents=True, exist_ok=True)

    train_loader, val_loader, test_loader, manifest = dp.build_loaders(cfg)
    with open(RESULTS / "data_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    model = Lab3CNN()
    optimizer = torch.optim.Adam(model.parameters(), lr=float(cfg["train"]["lr"]),
                                 weight_decay=float(cfg["train"]["weight_decay"]))
    epochs = int(cfg["train"]["epochs"])
    history = []
    best_val, best_state = -1.0, None
    for epoch in range(1, epochs + 1):
        model.train()
        started = time.perf_counter()
        total, correct, running = 0, 0, 0.0
        for x, y in train_loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            loss.backward()
            optimizer.step()
            running += loss.item() * y.size(0)
            correct += (logits.argmax(1) == y).sum().item()
            total += y.size(0)
        val_loss, val_acc, _, _ = evaluate(model, val_loader)
        row = {
            "epoch": epoch,
            "train_loss": running / total,
            "train_accuracy": 100.0 * correct / total,
            "val_loss": val_loss,
            "val_accuracy": val_acc,
            "seconds": time.perf_counter() - started,
        }
        history.append(row)
        print(f"project baseline | epoch {epoch}/{epochs} | loss {row['train_loss']:.4f} | val {val_acc:.2f}%")
        if val_acc > best_val:
            best_val = val_acc
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    pd.DataFrame(history).to_csv(RESULTS / "history.csv", index=False)

    model_path = RESULTS / "baseline.pt"
    torch.save(model.state_dict(), model_path)
    size_mb = model_path.stat().st_size / (1024 ** 2)

    test_loss, test_acc, preds, labels = evaluate(model, test_loader)
    macro_f1 = float(f1_score(labels, preds, average="macro"))
    per_class = {}
    for i, name in enumerate(dp.CLASSES):
        mask = labels == i
        per_class[name] = round(100.0 * float((preds[mask] == i).mean()), 2)
    lat = latency_ms(model)
    params = sum(p.numel() for p in model.parameters())
    c = cfg["constraints"]

    metrics = {
        "project": cfg["project_name"],
        "model": cfg["model"]["name"],
        "seed": seed,
        "epochs": epochs,
        "selected_by": "best validation accuracy",
        "best_val_accuracy": round(best_val, 3),
        "test_accuracy": round(test_acc, 3),
        "test_macro_f1": round(macro_f1, 4),
        "test_loss": round(test_loss, 4),
        "per_class_accuracy": per_class,
        "params": int(params),
        "size_mb": round(size_mb, 4),
        "latency_ms_batch1_cpu_1thread": round(lat, 4),
        "constraints": {
            "max_latency_ms": float(c["max_latency_ms"]),
            "max_size_mb": float(c["max_size_mb"]),
            "latency_ok": bool(lat <= float(c["max_latency_ms"])),
            "size_ok": bool(size_mb <= float(c["max_size_mb"])),
        },
        "reference_lab3_test_accuracy": float(cfg["reference"]["lab3_cnn_test_accuracy"]),
        "data": {
            "n_train": manifest["n_train"],
            "n_val": manifest["n_val"],
            "n_test": manifest["n_test"],
            "test_images_sha256": manifest["test_images_sha256"],
            "norm_mean_train_only": manifest["norm_mean_train_only"],
            "norm_std_train_only": manifest["norm_std_train_only"],
        },
        "environment": {
            "torch": torch.__version__,
            "python": platform.python_version(),
            "platform": platform.platform(),
            "machine": platform.machine(),
        },
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    with open(RESULTS / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    main()
