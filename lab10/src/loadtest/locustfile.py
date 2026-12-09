import json
import random
from pathlib import Path

import numpy as np
from locust import HttpUser, constant, task

LAB10 = Path(__file__).resolve().parents[2]
_card = json.loads((LAB10 / "model" / "model_card.json").read_text(encoding="utf-8"))
_mean = float(_card["preprocessing"]["mean"])
_std = float(_card["preprocessing"]["std"])
_images = np.load(LAB10 / "tests" / "fixtures" / "regression_1000.npz")["images"]
_norm = ((_images.astype(np.float32) / 255.0 - _mean) / _std).astype(np.float32)
PAYLOADS = [json.dumps({"image": np.round(x, 6).tolist()}).encode("utf-8") for x in _norm[:200]]
HEADERS = {"Content-Type": "application/json"}


class InferenceUser(HttpUser):
    wait_time = constant(0)

    def on_start(self):
        self.rng = random.Random(42 + id(self) % 1000)

    @task
    def predict(self):
        payload = PAYLOADS[self.rng.randrange(len(PAYLOADS))]
        with self.client.post("/predict", data=payload, headers=HEADERS, name="/predict",
                              catch_response=True) as r:
            if r.status_code != 200:
                r.failure(f"status {r.status_code}: {r.text[:200]}")
