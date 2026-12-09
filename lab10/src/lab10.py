import argparse
import json
import os
import platform
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
REPO = ROOT.parent
RESULTS = ROOT / "results"
LOGS = RESULTS / "logs"
REPORT_PATH = ROOT / "README.md"
LOCUSTFILE = SRC / "loadtest" / "locustfile.py"
LAB09_SUMMARY = REPO / "lab09" / "results" / "task2_latency_summary.csv"
LAB09_ENV = REPO / "lab09" / "results" / "environment.json"
LAB08_METRICS = REPO / "lab08" / "project" / "results" / "metrics.json"
RESULTS.mkdir(parents=True, exist_ok=True)
LOGS.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(SRC))
from app.config import load_config, load_model_card, regression_threshold, resolve
from app.monitoring import load_reference, image_features, retraining_decision
from app.preprocessing import VALID_MAX, VALID_MIN, normalize_raw

CFG = load_config()


def utc(ts=None):
    return datetime.fromtimestamp(ts if ts is not None else time.time(), tz=timezone.utc)


def md_table(df, digits=3):
    cols = list(df.columns)
    numeric = {c: pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c]) for c in cols}
    lines = ["| " + " | ".join(str(c) for c in cols) + " |",
             "|" + "|".join("---:" if numeric[c] else "---" for c in cols) + "|"]
    for i in range(len(df)):
        cells = []
        for c in cols:
            v = df[c].iloc[i]
            if isinstance(v, (float, np.floating)):
                if np.isnan(v):
                    cells.append("–")
                elif v != 0 and abs(v) < 1e-3:
                    cells.append(f"{v:.2e}")
                else:
                    cells.append(f"{v:.{digits}f}")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def wait_health(url, timeout=90):
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url + "/health", timeout=2) as r:
                if r.status == 200:
                    return json.loads(r.read().decode("utf-8"))
        except Exception:
            time.sleep(0.5)
    raise RuntimeError("service did not become healthy")


def start_server(lt, log_path):
    env = dict(os.environ)
    env["REQUEST_LOG"] = str(log_path)
    env["ALERT_LOG"] = str(LOGS / "loadtest_alerts.jsonl")
    env["PYTHONPATH"] = str(SRC) + os.pathsep + env.get("PYTHONPATH", "")
    out = open(RESULTS / "loadtest_server.log", "w", encoding="utf-8")
    cmd = [sys.executable, "-m", "uvicorn", "app.main:app", "--host", lt["host"], "--port", str(lt["port"]),
           "--workers", "1", "--log-level", "warning", "--no-access-log"]
    proc = subprocess.Popen(cmd, cwd=str(SRC), env=env, stdout=out, stderr=subprocess.STDOUT)
    return proc, out


def server_side_latency(log_path, start, end):
    vals = []
    if not Path(log_path).exists():
        return vals
    with open(log_path, "r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("status") != 200:
                continue
            t = datetime.fromisoformat(r["time"])
            if start <= t <= end:
                vals.append(r["latency_ms"])
    return vals


def run_loadtest():
    lt = CFG["loadtest"]
    url = f"http://{lt['host']}:{lt['port']}"
    log_path = resolve(lt["request_log"])
    if log_path.exists():
        log_path.unlink()
    proc, out = start_server(lt, log_path)
    rows = []
    try:
        health = wait_health(url)
        print(f"service up: {health}")
        for c in lt["concurrency"]:
            prefix = RESULTS / f"locust_c{c}"
            cmd = [sys.executable, "-m", "locust", "-f", str(LOCUSTFILE), "--headless",
                   "-u", str(c), "-r", str(c), "--run-time", f"{lt['duration_s']}s", "--host", url,
                   "--csv", str(prefix), "--only-summary", "--loglevel", "WARNING", "--stop-timeout", "5"]
            print(f"locust: {c} concurrent users for {lt['duration_s']} s")
            start = utc()
            subprocess.run(cmd, cwd=str(SRC))
            end = utc()
            stats = pd.read_csv(f"{prefix}_stats.csv")
            row = stats[stats["Name"] == "/predict"].iloc[0]
            server = server_side_latency(log_path, start, end)
            rows.append({
                "concurrency": int(c),
                "requests": int(row["Request Count"]),
                "failures": int(row["Failure Count"]),
                "throughput_rps": float(row["Requests/s"]),
                "p50_ms": float(row["50%"]),
                "p95_ms": float(row["95%"]),
                "p99_ms": float(row["99%"]),
                "mean_ms": float(row["Average Response Time"]),
                "server_p50_ms": float(np.percentile(server, 50)) if server else float("nan"),
                "server_p95_ms": float(np.percentile(server, 95)) if server else float("nan"),
                "server_p99_ms": float(np.percentile(server, 99)) if server else float("nan"),
            })
            hist = Path(f"{prefix}_stats_history.csv")
            if hist.exists():
                hist.unlink()
            time.sleep(3)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
        out.close()
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "task4_loadtest.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for col, mk in (("p50_ms", "o"), ("p95_ms", "s"), ("p99_ms", "^")):
        axes[0].plot(df["concurrency"], df[col], marker=mk, label=f"client {col[:-3]}")
    axes[0].plot(df["concurrency"], df["server_p50_ms"], "k--", marker=".", label="server-side p50 (handler)")
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_xticks(df["concurrency"])
    axes[0].set_xticklabels(df["concurrency"])
    axes[0].set_xlabel("Concurrent users")
    axes[0].set_ylabel("Latency (ms, log)")
    axes[0].set_title("Online latency vs concurrency")
    axes[0].grid(alpha=0.3, which="both")
    axes[0].legend()
    axes[1].bar(df["concurrency"].astype(str), df["throughput_rps"], color="#4C72B0")
    axes[1].set_xlabel("Concurrent users")
    axes[1].set_ylabel("Requests / s")
    axes[1].set_title("Throughput")
    axes[1].grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(RESULTS / "task4_loadtest.png", dpi=160)
    plt.close(fig)
    return df


def run_drift_demo():
    from fastapi.testclient import TestClient

    dd = CFG["drift_demo"]
    mon = CFG["monitoring"]
    req_log = resolve(mon["request_log"])
    alert_log = resolve(mon["alert_log"])
    for p in (req_log, alert_log):
        if p.exists():
            p.unlink()
    os.environ["REQUEST_LOG"] = str(req_log)
    os.environ["ALERT_LOG"] = str(alert_log)

    data = np.load(resolve(CFG["regression"]["fixture"]))
    images, labels = normalize_raw(data["images"]), data["labels"]
    reference = load_reference(resolve(mon["reference"]))
    baseline_acc = float(CFG["regression"]["lab8_accuracy"])
    rr = CFG["retraining"]
    rng = np.random.default_rng(int(dd["seed"]))

    from app.main import app
    rows, alerts, day_feats = [], [], {}
    with TestClient(app) as client:
        r = client.post("/predict", json={"image": (np.full((28, 28), 255.0)).tolist()})
        rejected_example = r.json()
        for day in range(1, int(dd["days"]) + 1):
            idx = rng.choice(len(images), int(dd["requests_per_day"]), replace=False)
            shift = float(dd["brightness_shift"]) if day >= int(dd["shift_from_day"]) else 0.0
            x = np.clip(images[idx] + shift, VALID_MIN, VALID_MAX).astype(np.float32)
            preds = []
            for i in range(len(idx)):
                body = client.post("/predict", json={"image": x[i].tolist()}).json()
                preds.append(body["predicted_class"])
            acc = float((np.array(preds) == labels[idx]).mean())
            res = client.get("/monitoring/drift", params={"window": len(idx), "tag": f"day-{day}"}).json()
            alerts.append(bool(res["alert"]))
            decision = retraining_decision(alerts, baseline_acc, acc, int(rr["consecutive_drift_days"]),
                                           float(rr["max_accuracy_drop"]))
            day_feats[day] = image_features(x)["mean_intensity"]
            row = {"day": day, "brightness_shift": shift, "requests": len(idx), "accuracy": acc,
                   "drift_alert": bool(res["alert"])}
            for name, f in res["features"].items():
                row[f"{name}_ks_p"] = f["ks_p_value"]
                row[f"{name}_psi"] = f["psi"]
            row["drift_streak_days"] = decision["drift_streak_days"]
            row["retrain"] = decision["retrain"]
            row["retrain_reason"] = "; ".join(decision["reasons"]) or "-"
            rows.append(row)
            print(f"day {day}: shift={shift} acc={acc:.3f} alert={res['alert']} retrain={decision['retrain']}")

        severe = np.clip(images + 0.6, VALID_MIN, VALID_MAX)[:, None].astype(np.float32)
        sev_acc = float((client.app.state.predictor.predict_proba(severe).argmax(1) == labels).mean())
        sev = retraining_decision([True], baseline_acc, sev_acc, int(rr["consecutive_drift_days"]),
                                  float(rr["max_accuracy_drop"]))

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "task6_drift_days.csv", index=False)
    extra = {"rejected_example": rejected_example, "severe_shift": 0.6, "severe_accuracy": sev_acc,
             "severe_decision": sev}
    (RESULTS / "task6_drift_extra.json").write_text(json.dumps(extra, indent=2), encoding="utf-8")

    fig, axes = plt.subplots(1, 3, figsize=(17, 4.6))
    bins = np.linspace(min(reference["mean_intensity"].min(), min(v.min() for v in day_feats.values())),
                       max(reference["mean_intensity"].max(), max(v.max() for v in day_feats.values())), 50)
    axes[0].hist(reference["mean_intensity"], bins=bins, density=True, alpha=0.5, label="training reference")
    axes[0].hist(day_feats[1], bins=bins, density=True, alpha=0.5, label="day 1 (normal)")
    last = max(day_feats)
    axes[0].hist(day_feats[last], bins=bins, density=True, alpha=0.5, label=f"day {last} (shifted)")
    axes[0].set_xlabel("Per-image mean intensity (normalized)")
    axes[0].set_title("Input distribution vs reference")
    axes[0].legend()
    p_cols = [c for c in df.columns if c.endswith("_ks_p")]
    for c in p_cols:
        axes[1].semilogy(df["day"], df[c].clip(lower=1e-300), marker="o", label=c.replace("_ks_p", ""))
    axes[1].axhline(float(mon["ks_p_threshold"]), color="red", ls="--", label="alert: p < 0.01")
    axes[1].set_xlabel("Day")
    axes[1].set_ylabel("KS p-value (log)")
    axes[1].set_title("KS test per day")
    axes[1].set_xticks(df["day"])
    axes[1].legend(fontsize=8)
    w = 0.25
    for k, c in enumerate([c for c in df.columns if c.endswith("_psi")]):
        axes[2].bar(df["day"] + (k - 1) * w, df[c], width=w, label=c.replace("_psi", ""))
    axes[2].axhline(float(mon["psi_threshold"]), color="red", ls="--", label="alert: PSI > 0.2")
    axes[2].set_xlabel("Day")
    axes[2].set_ylabel("PSI")
    axes[2].set_title("PSI per day")
    axes[2].set_xticks(df["day"])
    axes[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS / "task6_drift_demo.png", dpi=160)
    plt.close(fig)
    return df


def tail_lines(path, n):
    if not Path(path).exists():
        return []
    with open(path, "r", encoding="utf-8") as f:
        lines = [l.rstrip("\n") for l in f if l.strip()]
    return lines[-n:]


def write_report():
    card = load_model_card()
    mon, rr, lt = CFG["monitoring"], CFG["retraining"], CFG["loadtest"]
    lab8 = json.loads(LAB08_METRICS.read_text(encoding="utf-8"))
    lab9 = pd.read_csv(LAB09_SUMMARY).iloc[0]
    lab9_env = json.loads(LAB09_ENV.read_text(encoding="utf-8")) if LAB09_ENV.exists() else {}
    load_path = RESULTS / "task4_loadtest.csv"
    drift_path = RESULTS / "task6_drift_days.csv"
    lt_df = pd.read_csv(load_path) if load_path.exists() else None
    dr_df = pd.read_csv(drift_path) if drift_path.exists() else None
    extra = json.loads((RESULTS / "task6_drift_extra.json").read_text(encoding="utf-8")) \
        if (RESULTS / "task6_drift_extra.json").exists() else {}
    ci_path = RESULTS / "ci_runs.json"
    ci = json.loads(ci_path.read_text(encoding="utf-8")) if ci_path.exists() else []
    threshold = regression_threshold()
    lo, hi = card["input_schema"]["valid_range"]
    rejected_json = json.dumps(extra.get("rejected_example", {"error": "invalid_input", "message": "..."}), indent=2)

    if lt_df is not None:
        c1 = lt_df.iloc[0]
        cmax = lt_df.iloc[-1]
        best = lt_df.loc[lt_df["throughput_rps"].idxmax()]
        lt_table = md_table(lt_df[["concurrency", "requests", "failures", "throughput_rps", "p50_ms", "p95_ms",
                                   "p99_ms", "server_p50_ms", "server_p95_ms", "server_p99_ms"]], 2)
        cmp_df = pd.DataFrame([
            {"measurement": "Lab 9 offline, PyTorch batch 1, in-process", "p50_ms": lab9["p50_ms"],
             "p95_ms": lab9["p95_ms"], "p99_ms": lab9["p99_ms"]},
            {"measurement": "Lab 10 server-side handler, 1 user", "p50_ms": c1["server_p50_ms"],
             "p95_ms": c1["server_p95_ms"], "p99_ms": c1["server_p99_ms"]},
            {"measurement": "Lab 10 online end-to-end, 1 user", "p50_ms": c1["p50_ms"],
             "p95_ms": c1["p95_ms"], "p99_ms": c1["p99_ms"]},
            {"measurement": f"Lab 10 online end-to-end, {int(cmax['concurrency'])} users", "p50_ms": cmax["p50_ms"],
             "p95_ms": cmax["p95_ms"], "p99_ms": cmax["p99_ms"]},
        ])
        little = cmax["concurrency"] / cmax["throughput_rps"] * 1000.0
        if cmax["server_p50_ms"] < 3 * c1["server_p50_ms"]:
            server_text = (f"Server-side handler latency stays low as concurrency grows ({c1['server_p50_ms']:.2f} → "
                           f"{cmax['server_p50_ms']:.2f} ms p50), so the end-to-end growth comes from waiting in the "
                           f"queue of a single Uvicorn worker, not from slower inference.")
        else:
            server_text = (f"Server-side handler latency also grows ({c1['server_p50_ms']:.2f} → {cmax['server_p50_ms']:.2f} ms "
                           f"p50): handler threads and the Locust process compete for the same CPU cores, so part of "
                           f"the growth is CPU contention and part is queueing in a single Uvicorn worker.")
        lt_text = f"""{md_table(cmp_df, 3)}

- With one user the end-to-end p50 is **{c1['p50_ms']:.2f} ms**, about **{c1['p50_ms'] / lab9['p50_ms']:.0f}×** the offline Lab 9 p50 of {lab9['p50_ms']:.3f} ms. The model itself is a small part of it: the server-side handler time (JSON parsing of 784 floats, validation, inference, logging) is {c1['server_p50_ms']:.2f} ms, and the rest is HTTP, the event loop/threadpool hand-off and client overhead. Offline benchmarks therefore strongly underestimate what a user sees.
- Throughput saturates at about **{best['throughput_rps']:.0f} requests/s** (reached at {int(best['concurrency'])} users). After that, more users only add queueing: at {int(cmax['concurrency'])} users p50 grows to **{cmax['p50_ms']:.0f} ms** and p99 to **{cmax['p99_ms']:.0f} ms**. Little's law gives the same picture: {int(cmax['concurrency'])} users / {cmax['throughput_rps']:.0f} req/s ≈ {little:.0f} ms average time in system.
- {server_text}
- Failures: **{int(lt_df['failures'].sum())}** out of {int(lt_df['requests'].sum())} requests.
- Limitations: Locust ran on the same laptop as the service, so at 50–100 users the load generator competes with the server for CPU; Locust also reports percentiles above 100 ms rounded to two significant digits."""
    else:
        lt_table = "_Load test not run yet (`python lab10/src/lab10.py loadtest`)._"
        lt_text = ""

    if ci:
        ci_df = pd.DataFrame(ci)
        ci_lines = md_table(ci_df, 0)
    else:
        ci_lines = "_CI runs will be listed here after the workflow has run on GitHub (Actions tab)._"

    if dr_df is not None:
        show = dr_df[["day", "brightness_shift", "accuracy", "mean_intensity_ks_p", "mean_intensity_psi",
                      "std_intensity_ks_p", "ink_fraction_ks_p", "drift_alert", "drift_streak_days", "retrain",
                      "retrain_reason"]]
        first_alert = dr_df[dr_df["drift_alert"]]["day"].min() if dr_df["drift_alert"].any() else None
        first_retrain = dr_df[dr_df["retrain"]]["day"].min() if dr_df["retrain"].any() else None
        dr_text = md_table(show, 4)
        alert_lines = "\n".join(tail_lines(resolve(mon["alert_log"]), 5))
        req_lines = "\n".join(tail_lines(resolve(mon["request_log"]), 3))
        normal_acc = dr_df[dr_df["brightness_shift"] == 0]["accuracy"].mean()
        shifted_acc = dr_df[dr_df["brightness_shift"] > 0]["accuracy"].mean()
        sev_acc = extra.get("severe_accuracy", float("nan"))
        sev_reason = "; ".join(extra.get("severe_decision", {}).get("reasons", [])) or "-"
        normal_days = dr_df[dr_df["brightness_shift"] == 0]
        false_alarms = int(normal_days["drift_alert"].sum())
        fa_text = ("Days without shift: **no alert** (no feature with p < 0.01 or PSI > 0.2)." if false_alarms == 0 else
                   f"Days without shift: {false_alarms} false alarm(s) — with three features and two tests per check, "
                   f"some false positives are expected; this is one reason the policy waits for 3 consecutive days.")
        drop = float(CFG["regression"]["lab8_accuracy"]) - shifted_acc
        order_text = ("the drop is smaller than 5 points, so the drift rule fires before the accuracy rule — "
                      "drift monitoring gives an early warning without needing labels" if drop <= 0.05 else
                      "the drop is larger than 5 points, so the accuracy rule would also fire")
        drift_summary = f"""- {fa_text}
- First drift alert on **day {first_alert}**; shifted inputs start on day {int(CFG['drift_demo']['shift_from_day'])}. `mean_intensity` reacts most strongly (smallest KS p-value, largest PSI).
- Retraining is triggered on **day {first_retrain}** ({dr_df[dr_df['day'] == first_retrain]['retrain_reason'].iloc[0] if first_retrain is not None else '-'}). Accuracy on the labelled sample went from {normal_acc:.3f} (normal days) to {shifted_acc:.3f} (shifted days); {order_text}.
- Severe shift check (+0.6, all 1000 fixture images): accuracy **{sev_acc:.3f}** vs {float(CFG['regression']['lab8_accuracy']):.4f} → policy decision: {sev_reason}."""
    else:
        dr_text = "_Drift demo not run yet (`python lab10/src/lab10.py drift`)._"
        alert_lines = req_lines = drift_summary = ""

    text = f"""# Lab 10: Deployment and MLOps

**Student:** Kyrylo
**Student ID:** 71608
**Dataset:** Fashion-MNIST
**Service:** FastAPI + Uvicorn, PyTorch CPU inference
**Run date (UTC):** {utc().isoformat(timespec='seconds')}
**Machine:** {lab9_env.get('cpu_name', platform.processor())}, Python {platform.python_version()}

## 1. Task 1 — Final Model Artifact and Schemas

The final artifact is the project baseline CNN trained in Lab 8 (`lab08/project/results/baseline.pt`), copied to `src/model/fashion_cnn_v1.pt` and described by `src/model/model_card.json`. It was chosen over the Lab 7/8 compressed variants because it is already tiny ({card['params']:,} parameters, {card['size_mb']:.3f} MB), meets the project constraints, and keeps the serving stack simple (one PyTorch state_dict, no quantization backend dependency).

| Property | Value |
|---|---|
| Version | {card['version']} |
| SHA-256 | `{card['artifact_sha256'][:16]}…` (checked at startup) |
| Architecture | {card['architecture']} |
| Lab 8 test accuracy | {card['lab8_test_accuracy']:.4f} |
| Lab 8 macro-F1 | {card['lab8_test_macro_f1']:.4f} |

**Input schema** — JSON body `{{"image": [[...28 floats...], ...28 rows...]}}`:

| Field | Type | Shape | Constraint |
|---|---|---|---|
| `image` | float32, grayscale | 28 × 28 | normalized `(pixel/255 − {card['preprocessing']['mean']:.4f}) / {card['preprocessing']['std']:.4f}`, valid range [{lo:.4f}, {hi:.4f}], finite |

**Output schema**:

| Field | Type | Meaning |
|---|---|---|
| `probabilities` | list of 10 float | softmax over the classes, sum = 1 |
| `predicted_class` | int 0–9 | argmax |
| `label` | str | class name ({', '.join(card['output_schema']['classes'])}) |
| `confidence` | float | max probability |
| `model_version`, `request_id`, `latency_ms` | metadata | for tracing and monitoring |

The normalization constants live only in the model card and are read by both the service and the tests, so training and serving cannot silently diverge.

## 2. Task 2 — REST Service (FastAPI)

Code: `src/app/` (`main.py`, `model.py`, `preprocessing.py`, `monitoring.py`, `schema.py`, `config.py`).

- **Model loaded once at startup** in the FastAPI `lifespan` handler: checksum verified against the model card, `state_dict` loaded with `weights_only=True`, one warm-up call. `Predictor.load_count` is exposed by `/health` and asserted in tests.
- `POST /predict` — returns the output schema above.
- `GET /health` — status, model version, load count, uptime.
- `GET /monitoring/drift` — runs the drift check on the most recent requests (Task 6).
- **Validation with clear 400 errors**: wrong shape, ragged rows, non-numeric values, NaN/inf, values outside the normalized range (typical mistake: sending raw 0–255 pixels), missing field or invalid JSON. FastAPI's default 422 is replaced by 400 with a JSON body `{{"error": ..., "message": ...}}`. Example:

```json
{rejected_json}
```

Run locally:

```bash
cd lab10/src
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

## 3. Task 3 — Tests (pytest)

| File | What it checks |
|---|---|
| `src/tests/test_preprocessing.py` | normalization formula, shape/range/NaN validation errors, softmax, input hash, drift features, PSI/KS drift detection, retraining policy |
| `src/tests/test_api.py` | `TestClient`: `/health`, valid prediction schema, agreement with direct model call, model loaded once, 400 errors for 6 kinds of bad input, request logging, drift endpoint alert |
| `src/tests/test_regression.py` | accuracy on the fixed 1000-image test subset (`src/tests/fixtures/regression_1000.npz`, seed 42) ≥ threshold |

Regression threshold = Lab 8 accuracy − 0.02 = {float(CFG['regression']['lab8_accuracy']):.4f} − {float(CFG['regression']['margin']):.2f} = **{threshold:.4f}**. The fixture is committed, so CI does not need to download the dataset and always evaluates exactly the same images.

```bash
cd lab10/src
pytest -v
```

## 4. Task 4 — Load Test (Locust)

`src/loadtest/locustfile.py`: closed-loop users with zero think time, each sending pre-serialized normalized images from the fixture. One Uvicorn worker, model on {CFG['model']['threads']} intra-op thread, {lt['duration_s']} s per level. Client percentiles from Locust, server-side handler latency from the request log.

{lt_table}

![Load test](results/task4_loadtest.png)

Comparison with the Lab 9 offline benchmark:

{lt_text}

## 5. Task 5 — CI with GitHub Actions

Workflow: `.github/workflows/lab10-ci.yml` — on every push and pull request: checkout → Python 3.11 → install CPU-only PyTorch and `lab10/src/requirements-service.txt` → `pytest -v` in `lab10/src/` → upload JUnit XML.

{ci_lines}

The deliberately failing run raised the regression margin so the threshold became impossible to reach; the regression test failed and the workflow was red. Reverting the commit made the pipeline green again. This shows that CI blocks a model or code change that degrades accuracy.

## 6. Task 6 — Monitoring, Drift and Retraining Policy

### Request logging

Every request is appended to `results/logs/requests.jsonl` (thread-safe JSON Lines): `time`, `request_id`, `status`, `input_hash` (SHA-256 of the float32 input, first 16 hex chars), `prediction`, `label`, `confidence`, `latency_ms`, `model_version` and three input summary features used for drift. Rejected requests are logged with `status: 400` and the error message. Last lines of the demo log:

```
{req_lines}
```

### Drift detection

Reference: per-image features of 5,000 training images (`src/model/reference_stats.npz`): mean intensity, intensity std, ink fraction (share of pixels brighter than 0.5). The most recent {mon['window']} successful requests are compared with the reference using **KS test** (`scipy.stats.ks_2samp`) and **PSI** (10 quantile bins of the reference). **Alert if p < {mon['ks_p_threshold']} or PSI > {mon['psi_threshold']}** on any feature; alerts are written to `results/logs/alerts.jsonl` and to the service log as `WARNING`.

Simulation (`python lab10/src/lab10.py drift`): {CFG['drift_demo']['days']} "days" × {CFG['drift_demo']['requests_per_day']} requests through the real API; from day {CFG['drift_demo']['shift_from_day']} inputs are shifted by **+{CFG['drift_demo']['brightness_shift']}** in normalized units (≈ {CFG['drift_demo']['brightness_shift'] * float(card['preprocessing']['std']) * 255:.0f} grey levels brighter, e.g. a new camera or lighting). Ground-truth labels are used only to compute daily accuracy, as delayed feedback would be in production.

{dr_text}

![Drift demo](results/task6_drift_demo.png)

{drift_summary}

Alert log (`results/logs/alerts.jsonl`):

```
{alert_lines}
```

### Retraining trigger policy

Retrain (and re-run the full CI regression suite before redeploying) when **either**:

1. a drift alert has been raised on **{rr['consecutive_drift_days']} consecutive days** (one drift check per day on that day's traffic), or
2. accuracy on labelled feedback drops by **more than {rr['max_accuracy_drop'] * 100:.0f} percentage points** relative to the Lab 8 accuracy ({float(CFG['regression']['lab8_accuracy']):.4f}).

A single-day alert only notifies; it can be a one-off batch (one customer, one camera). The policy is implemented in `app.monitoring.retraining_decision` and unit-tested. The new model must pass the same regression test and get a new version and checksum in the model card.

### Hidden technical debt

1. **Training–serving skew through duplicated preprocessing and model code.** The CNN class and the normalization exist both in the Lab 8 training pipeline and in this service. Today they are kept in sync by hand (constants are read from the model card, the checksum is verified), but if the training pipeline changes (new mean/std, resize, different architecture) the service would still load and serve wrong predictions without any error. A shared package or exporting a self-contained graph (TorchScript/ONNX with preprocessing) would remove this coupling.
2. **Monitoring that only sees what it measures (feedback and data-dependency debt).** Drift is detected on three hand-picked summary features of the input. Changes that keep brightness and contrast the same (new clothing styles, rotated images, a new class) would not raise an alert, and accuracy monitoring depends on labels that do not exist in production. The thresholds (p < 0.01, PSI > 0.2, 3 days) are configuration that is easy to change and hard to validate — classic configuration debt.

Other debt noted: a single Uvicorn worker is a scaling bottleneck; logs are local files without rotation; the drift reference is fixed and must be regenerated after every retraining.

## 7. Task 7 — Deployed Prototype (Project Milestone)

The project model is now available as a running HTTP service with health check, validation, logging, drift monitoring, tests and CI. Optional Docker image:

```bash
cd lab10/src
docker build -t fashion-cnn:1.0.0 .
docker run -p 8000:8000 fashion-cnn:1.0.0
curl http://127.0.0.1:8000/health
```

Reproduce everything:

```bash
python lab10/src/build_artifacts.py        # model card, regression fixture, drift reference
cd lab10/src && pytest -v && cd ../..     # tests
python lab10/src/lab10.py all             # load test + drift demo + report
```

## 8. Graded Evidence

- Passing CI: `.github/workflows/lab10-ci.yml`, runs listed in Section 5
- Local test run: `results/task3_pytest_output.txt`
- Load-test table: `results/task4_loadtest.csv`, `results/task4_loadtest.png`, raw Locust CSVs `results/locust_c*_stats.csv`
- Drift alert demonstration in logs: `results/logs/requests.jsonl`, `results/logs/alerts.jsonl`, `results/task6_drift_days.csv`, `results/task6_drift_demo.png`
- Debt analysis: Section 6
"""
    REPORT_PATH.write_text(text, encoding="utf-8")
    print(f"Report: {REPORT_PATH}")


def run_tests():
    proc = subprocess.run([sys.executable, "-m", "pytest", "-v", "-p", "no:cacheprovider"], cwd=str(SRC),
                          capture_output=True, text=True, encoding="utf-8", errors="replace")
    output = proc.stdout + proc.stderr
    (RESULTS / "task3_pytest_output.txt").write_text(output, encoding="utf-8")
    print(output[-3000:])
    if proc.returncode != 0:
        raise SystemExit(f"pytest failed with exit code {proc.returncode}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("step", nargs="?", default="all", choices=["all", "tests", "loadtest", "drift", "report"])
    args = parser.parse_args()
    if args.step in ("all", "tests"):
        run_tests()
    if args.step in ("all", "loadtest"):
        print(run_loadtest().to_string(index=False))
    if args.step in ("all", "drift"):
        print(run_drift_demo().to_string(index=False))
    write_report()


if __name__ == "__main__":
    main()
