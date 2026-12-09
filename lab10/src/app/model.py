import hashlib
import threading

import numpy as np
import torch
import torch.nn as nn

from .config import load_config, load_model_card, resolve


class FashionCNN(nn.Module):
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


class ModelIntegrityError(RuntimeError):
    pass


class Predictor:
    load_count = 0
    _count_lock = threading.Lock()

    def __init__(self, artifact=None, card=None, threads=None):
        cfg = load_config()
        self.card = card or load_model_card()
        self.artifact = resolve(artifact or cfg["model"]["artifact"])
        self.version = self.card["version"]
        digest = hashlib.sha256(self.artifact.read_bytes()).hexdigest()
        if digest != self.card["artifact_sha256"]:
            raise ModelIntegrityError(f"artifact checksum mismatch: {digest} != {self.card['artifact_sha256']}")
        torch.set_num_threads(int(threads or cfg["model"]["threads"]))
        self.model = FashionCNN()
        self.model.load_state_dict(torch.load(self.artifact, map_location="cpu", weights_only=True))
        self.model.eval()
        with torch.inference_mode():
            self.model(torch.zeros(1, 1, 28, 28))
        with Predictor._count_lock:
            Predictor.load_count += 1

    def predict_proba(self, x):
        x = np.ascontiguousarray(x, dtype=np.float32)
        with torch.inference_mode():
            logits = self.model(torch.from_numpy(x))
            return torch.softmax(logits, dim=1).numpy()
