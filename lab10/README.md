# Lab 10: Deployment and MLOps

**Student:** Kyrylo
**Student ID:** 71608
**Dataset:** Fashion-MNIST
**Service:** FastAPI + Uvicorn, PyTorch CPU inference
**Run date (UTC):** 2026-12-09T00:12:35+00:00  
**Machine:** AMD Ryzen 9 5900HX with Radeon Graphics, Python 3.11.9

## 1. Task 1 — Final Model Artifact and Schemas

The final artifact is the project baseline CNN trained in Lab 8 (`lab08/project/results/baseline.pt`), copied to `src/model/fashion_cnn_v1.pt` and described by `src/model/model_card.json`. It was chosen over the Lab 7/8 compressed variants because it is already tiny (20,490 parameters, 0.081 MB), meets the project constraints, and keeps the serving stack simple (one PyTorch state_dict, no quantization backend dependency).

| Property | Value |
|---|---|
| Version | 1.0.0 |
| SHA-256 | `07cf688d18bae55a…` (checked at startup) |
| Architecture | Conv(1->16,3x3)-ReLU-MaxPool-Conv(16->32,3x3)-ReLU-MaxPool-Linear(1568->10) |
| Lab 8 test accuracy | 0.8949 |
| Lab 8 macro-F1 | 0.8954 |

**Input schema** — JSON body `{"image": [[...28 floats...], ...28 rows...]}`:

| Field | Type | Shape | Constraint |
|---|---|---|---|
| `image` | float32, grayscale | 28 × 28 | normalized `(pixel/255 − 0.2859) / 0.3529`, valid range [-0.8100, 2.0233], finite |

**Output schema**:

| Field | Type | Meaning |
|---|---|---|
| `probabilities` | list of 10 float | softmax over the classes, sum = 1 |
| `predicted_class` | int 0–9 | argmax |
| `label` | str | class name (T-shirt/top, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, Ankle boot) |
| `confidence` | float | max probability |
| `model_version`, `request_id`, `latency_ms` | metadata | for tracing and monitoring |

The normalization constants live only in the model card and are read by both the service and the tests, so training and serving cannot silently diverge.

## 2. Task 2 — REST Service (FastAPI)

Code: `src/app/` (`main.py`, `model.py`, `preprocessing.py`, `monitoring.py`, `schema.py`, `config.py`).

- **Model loaded once at startup** in the FastAPI `lifespan` handler: checksum verified against the model card, `state_dict` loaded with `weights_only=True`, one warm-up call. `Predictor.load_count` is exposed by `/health` and asserted in tests.
- `POST /predict` — returns the output schema above.
- `GET /health` — status, model version, load count, uptime.
- `GET /monitoring/drift` — runs the drift check on the most recent requests (Task 6).
- **Validation with clear 400 errors**: wrong shape, ragged rows, non-numeric values, NaN/inf, values outside the normalized range (typical mistake: sending raw 0–255 pixels), missing field or invalid JSON. FastAPI's default 422 is replaced by 400 with a JSON body `{"error": ..., "message": ...}`. Example:

```json
{
  "error": "invalid_input",
  "message": "pixel values must be normalized as (x/255 - 0.2859) / 0.3529, i.e. in [-0.8100, 2.0233]; got min=255.0000, max=255.0000"
}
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

Regression threshold = Lab 8 accuracy − 0.02 = 0.8949 − 0.02 = **0.8749**. The fixture is committed, so CI does not need to download the dataset and always evaluates exactly the same images.

```bash
cd lab10/src
pytest -v
```

## 4. Task 4 — Load Test (Locust)

`src/loadtest/locustfile.py`: closed-loop users with zero think time, each sending pre-serialized normalized images from the fixture. One Uvicorn worker, model on 1 intra-op thread, 30 s per level. Client percentiles from Locust, server-side handler latency from the request log.

| concurrency | requests | failures | throughput_rps | p50_ms | p95_ms | p99_ms | server_p50_ms | server_p95_ms | server_p99_ms |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 5228 | 0 | 214.43 | 3.00 | 5.00 | 12.00 | 0.78 | 1.28 | 1.95 |
| 10 | 11233 | 0 | 383.62 | 20.00 | 37.00 | 92.00 | 3.68 | 7.20 | 11.89 |
| 50 | 10865 | 0 | 371.05 | 110.00 | 170.00 | 910.00 | 4.00 | 7.83 | 16.93 |
| 100 | 9990 | 0 | 342.31 | 220.00 | 390.00 | 2200.00 | 3.94 | 8.33 | 18.82 |

![Load test](results/task4_loadtest.png)

Comparison with the Lab 9 offline benchmark:

| measurement | p50_ms | p95_ms | p99_ms |
|---|---:|---:|---:|
| Lab 9 offline, PyTorch batch 1, in-process | 0.199 | 0.208 | 0.219 |
| Lab 10 server-side handler, 1 user | 0.775 | 1.276 | 1.951 |
| Lab 10 online end-to-end, 1 user | 3.000 | 5.000 | 12.000 |
| Lab 10 online end-to-end, 100 users | 220.000 | 390.000 | 2200.000 |

- With one user the end-to-end p50 is **3.00 ms**, about **15×** the offline Lab 9 p50 of 0.199 ms. The model itself is a small part of it: the server-side handler time (JSON parsing of 784 floats, validation, inference, logging) is 0.78 ms, and the rest is HTTP, the event loop/threadpool hand-off and client overhead. Offline benchmarks therefore strongly underestimate what a user sees.
- Throughput saturates at about **384 requests/s** (reached at 10 users). After that, more users only add queueing: at 100 users p50 grows to **220 ms** and p99 to **2200 ms**. Little's law gives the same picture: 100 users / 342 req/s ≈ 292 ms average time in system.
- Server-side handler latency also grows (0.78 → 3.94 ms p50): handler threads and the Locust process compete for the same CPU cores, so part of the growth is CPU contention and part is queueing in a single Uvicorn worker.
- Failures: **0** out of 37316 requests.
- Limitations: Locust ran on the same laptop as the service, so at 50–100 users the load generator competes with the server for CPU; Locust also reports percentiles above 100 ms rounded to two significant digits.

## 5. Task 5 — CI with GitHub Actions

Workflow: `.github/workflows/lab10-ci.yml` — on every push and pull request: checkout → Python 3.11 → install CPU-only PyTorch and `lab10/src/requirements-service.txt` → `pytest -v` in `lab10/src/` → upload JUnit XML.

| run | commit | change | result | link |
|---|---|---|---|---|
| 1 — Lab 10 added | 9a32d87 | service, tests, workflow | passed | [run 48196554103](https://github.com/Kiriko-PROgramer/ML_LABS_71608/actions/runs/48196554103) |
| 2 — deliberate failure | c913895 | regression margin 0.02 → -0.2 (threshold 1.0949) | failed at `Run tests` (regression test) | [run 48197075771](https://github.com/Kiriko-PROgramer/ML_LABS_71608/actions/runs/48197075771) |
| 3 — revert | adf7be8 | `git revert` of run 2 | passed | [run 48197132149](https://github.com/Kiriko-PROgramer/ML_LABS_71608/actions/runs/48197132149) |

The deliberately failing run raised the regression margin so the threshold became impossible to reach; the regression test failed and the workflow was red. Reverting the commit made the pipeline green again. This shows that CI blocks a model or code change that degrades accuracy.

## 6. Task 6 — Monitoring, Drift and Retraining Policy

### Request logging

Every request is appended to `results/logs/requests.jsonl` (thread-safe JSON Lines): `time`, `request_id`, `status`, `input_hash` (SHA-256 of the float32 input, first 16 hex chars), `prediction`, `label`, `confidence`, `latency_ms`, `model_version` and three input summary features used for drift. Rejected requests are logged with `status: 400` and the error message. Last lines of the demo log:

```
{"time":"2026-12-09T00:12:34.545+00:00","request_id":"cd823c5d444a","status":200,"input_hash":"1ffa582899740467","prediction":0,"label":"T-shirt/top","confidence":0.623476,"latency_ms":1.1945,"model_version":"1.0.0","features":{"mean_intensity":0.541075,"std_intensity":1.195172,"ink_fraction":0.428571}}
{"time":"2026-12-09T00:12:34.550+00:00","request_id":"9a006c479e34","status":200,"input_hash":"73029c7f756cccf1","prediction":4,"label":"Coat","confidence":0.847298,"latency_ms":1.0654,"model_version":"1.0.0","features":{"mean_intensity":0.714998,"std_intensity":1.029193,"ink_fraction":0.567602}}
{"time":"2026-12-09T00:12:34.556+00:00","request_id":"83270973d305","status":200,"input_hash":"1e2f7adf82895446","prediction":0,"label":"T-shirt/top","confidence":0.764247,"latency_ms":1.2881,"model_version":"1.0.0","features":{"mean_intensity":0.720072,"std_intensity":1.197528,"ink_fraction":0.506378}}
```

### Drift detection

Reference: per-image features of 5,000 training images (`src/model/reference_stats.npz`): mean intensity, intensity std, ink fraction (share of pixels brighter than 0.5). The most recent 200 successful requests are compared with the reference using **KS test** (`scipy.stats.ks_2samp`) and **PSI** (10 quantile bins of the reference). **Alert if p < 0.01 or PSI > 0.2** on any feature; alerts are written to `results/logs/alerts.jsonl` and to the service log as `WARNING`.

Simulation (`python lab10/src/lab10.py drift`): 5 "days" × 200 requests through the real API; from day 3 inputs are shifted by **+0.3** in normalized units (≈ 27 grey levels brighter, e.g. a new camera or lighting). Ground-truth labels are used only to compute daily accuracy, as delayed feedback would be in production.

| day | brightness_shift | accuracy | mean_intensity_ks_p | mean_intensity_psi | std_intensity_ks_p | ink_fraction_ks_p | drift_alert | drift_streak_days | retrain | retrain_reason |
|---:|---:|---:|---:|---:|---:|---:|---|---:|---|---|
| 1 | 0.0000 | 0.9300 | 0.3686 | 0.0565 | 0.6999 | 0.6672 | False | 0 | False | - |
| 2 | 0.0000 | 0.9050 | 0.2809 | 0.0414 | 0.6485 | 0.0748 | False | 0 | False | - |
| 3 | 0.3000 | 0.8650 | 3.88e-21 | 1.7545 | 0.3227 | 0.0061 | True | 1 | False | - |
| 4 | 0.3000 | 0.9150 | 8.07e-15 | 1.5847 | 0.3127 | 0.0657 | True | 2 | False | - |
| 5 | 0.3000 | 0.9100 | 1.54e-24 | 1.8156 | 0.4345 | 4.26e-04 | True | 3 | True | drift alert on 3 consecutive days (>= 3) |

![Drift demo](results/task6_drift_demo.png)

- Days without shift: **no alert** (no feature with p < 0.01 or PSI > 0.2).
- First drift alert on **day 3**; shifted inputs start on day 3. `mean_intensity` reacts most strongly (smallest KS p-value, largest PSI).
- Retraining is triggered on **day 5** (drift alert on 3 consecutive days (>= 3)). Accuracy on the labelled sample went from 0.917 (normal days) to 0.897 (shifted days); the drop is smaller than 5 points, so the drift rule fires before the accuracy rule — drift monitoring gives an early warning without needing labels.
- Severe shift check (+0.6, all 1000 fixture images): accuracy **0.716** vs 0.8949 → policy decision: accuracy dropped by 0.179 (> 0.05).

Alert log (`results/logs/alerts.jsonl`):

```
{"time":"2026-12-09T00:12:32.756+00:00","type":"drift_alert","tag":"day-3","n_samples":200,"reasons":["mean_intensity: KS p=3.88e-21 < 0.01","mean_intensity: PSI=1.754 > 0.2","ink_fraction: KS p=6.10e-03 < 0.01"]}
{"time":"2026-12-09T00:12:33.670+00:00","type":"drift_alert","tag":"day-4","n_samples":200,"reasons":["mean_intensity: KS p=8.07e-15 < 0.01","mean_intensity: PSI=1.585 > 0.2"]}
{"time":"2026-12-09T00:12:34.573+00:00","type":"drift_alert","tag":"day-5","n_samples":200,"reasons":["mean_intensity: KS p=1.54e-24 < 0.01","mean_intensity: PSI=1.816 > 0.2","ink_fraction: KS p=4.26e-04 < 0.01"]}
```

### Retraining trigger policy

Retrain (and re-run the full CI regression suite before redeploying) when **either**:

1. a drift alert has been raised on **3 consecutive days** (one drift check per day on that day's traffic), or
2. accuracy on labelled feedback drops by **more than 5 percentage points** relative to the Lab 8 accuracy (0.8949).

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
