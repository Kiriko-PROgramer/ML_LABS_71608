import hashlib
import json
import logging
import threading
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy import stats

from .preprocessing import MEAN, STD

FEATURES = ("mean_intensity", "std_intensity", "ink_fraction")
INK_LEVEL = (0.5 - MEAN) / STD

log = logging.getLogger("lab10.monitoring")


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def input_hash(arr):
    return hashlib.sha256(np.ascontiguousarray(arr, dtype=np.float32).tobytes()).hexdigest()[:16]


def image_features(x):
    x = np.asarray(x, dtype=np.float32).reshape(-1, 28 * 28)
    feats = {
        "mean_intensity": x.mean(axis=1),
        "std_intensity": x.std(axis=1),
        "ink_fraction": (x > INK_LEVEL).mean(axis=1),
    }
    return {k: v.astype(np.float64) for k, v in feats.items()}


class JsonlWriter:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def write(self, record):
        line = json.dumps(record, separators=(",", ":"))
        with self._lock:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(line + "\n")


def read_recent(path, n):
    path = Path(path)
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8") as f:
        lines = deque(f, maxlen=n)
    out = []
    for line in lines:
        line = line.strip()
        if line:
            out.append(json.loads(line))
    return out


def load_reference(path):
    data = np.load(path)
    return {k: data[k].astype(np.float64) for k in FEATURES}


def psi(reference, current, bins=10, eps=1e-6):
    reference = np.asarray(reference, dtype=np.float64)
    current = np.asarray(current, dtype=np.float64)
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    ref_p = np.histogram(reference, edges)[0] / reference.size
    cur_p = np.histogram(current, edges)[0] / current.size
    ref_p = np.clip(ref_p, eps, None)
    cur_p = np.clip(cur_p, eps, None)
    return float(np.sum((cur_p - ref_p) * np.log(cur_p / ref_p)))


def detect_drift(reference, records, p_threshold=0.01, psi_threshold=0.2, bins=10, min_samples=30):
    ok = [r for r in records if r.get("status") == 200 and "features" in r]
    result = {"time": utc_now(), "n_samples": len(ok), "alert": False, "reasons": [], "features": {}}
    if len(ok) < min_samples:
        result["status"] = "insufficient_data"
        return result
    result["status"] = "ok"
    for name in FEATURES:
        cur = np.array([r["features"][name] for r in ok], dtype=np.float64)
        ks = stats.ks_2samp(reference[name], cur)
        value = psi(reference[name], cur, bins=bins)
        result["features"][name] = {
            "ks_statistic": float(ks.statistic),
            "ks_p_value": float(ks.pvalue),
            "psi": value,
            "reference_mean": float(reference[name].mean()),
            "current_mean": float(cur.mean()),
        }
        if ks.pvalue < p_threshold:
            result["reasons"].append(f"{name}: KS p={ks.pvalue:.2e} < {p_threshold}")
        if value > psi_threshold:
            result["reasons"].append(f"{name}: PSI={value:.3f} > {psi_threshold}")
    result["alert"] = bool(result["reasons"])
    return result


def retraining_decision(daily_alerts, baseline_accuracy=None, current_accuracy=None,
                        consecutive_days=3, max_accuracy_drop=0.05):
    streak = 0
    for flag in reversed(list(daily_alerts)):
        if not flag:
            break
        streak += 1
    reasons = []
    if streak >= consecutive_days:
        reasons.append(f"drift alert on {streak} consecutive days (>= {consecutive_days})")
    drop = None
    if baseline_accuracy is not None and current_accuracy is not None:
        drop = float(baseline_accuracy) - float(current_accuracy)
        if drop > max_accuracy_drop:
            reasons.append(f"accuracy dropped by {drop:.3f} (> {max_accuracy_drop})")
    return {"retrain": bool(reasons), "drift_streak_days": streak, "accuracy_drop": drop, "reasons": reasons}
