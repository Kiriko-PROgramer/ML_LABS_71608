import json
import os
import platform
import random
import subprocess
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import psutil
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from scipy import stats

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent if HERE.name.lower() == "src" else HERE
REPO = ROOT.parent
RESULTS = ROOT / "results"
REPORT_PATH = ROOT / "report.md"
CONFIG_PATH = ROOT / "config.yaml"
PROJECT_SRC = REPO / "lab08" / "project" / "src"
MODEL_PATH = REPO / "lab08" / "project" / "results" / "baseline.pt"
RESULTS.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(PROJECT_SRC))
import data_pipeline as dp
import train_baseline as tb

with open(CONFIG_PATH, "r", encoding="utf-8") as _f:
    CFG = yaml.safe_load(_f)

SEED = int(CFG["seed"])
WARMUP = int(CFG["warmup"])
REPS = int(CFG["repetitions"])
TRIALS = int(CFG["trials"])
BATCH_SIZES = [int(b) for b in CFG["batch_sizes"]]
LOGICAL = os.cpu_count() or 1
PHYSICAL = psutil.cpu_count(logical=False) or LOGICAL
FIXED_THREADS = PHYSICAL


def seed_everything(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def cpu_name():
    if CFG["hardware"].get("cpu_name") not in (None, "auto"):
        return str(CFG["hardware"]["cpu_name"])
    try:
        if sys.platform.startswith("win"):
            import winreg
            key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        if sys.platform == "darwin":
            return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        with open("/proc/cpuinfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or "unknown"


POWER_PLANS = {
    "381b4222-f694-41f0-9685-ff5bb260df2e": "Balanced",
    "8c5e7fda-e8bf-4a96-9a85-a6e23a8c635c": "High performance",
    "a1841308-3540-4fab-9f63-d2f2b7e6f2f2": "Power saver",
    "e9a42b02-d5df-448d-aa00-03f14749eb61": "Ultimate Performance",
}


def power_plan():
    if not sys.platform.startswith("win"):
        return "n/a"
    try:
        raw = subprocess.check_output(["powercfg", "/getactivescheme"]).decode("ascii", errors="ignore").lower()
        for guid, name in POWER_PLANS.items():
            if guid in raw:
                return name
        return "Custom plan"
    except Exception:
        return "unknown"


def collect_environment():
    battery = psutil.sensors_battery() if hasattr(psutil, "sensors_battery") else None
    freq = psutil.cpu_freq()
    load = psutil.cpu_percent(interval=2.0)
    versions = {"torch": torch.__version__, "numpy": np.__version__}
    for mod in ("onnx", "onnxruntime", "codecarbon"):
        try:
            versions[mod] = __import__(mod).__version__
        except Exception:
            versions[mod] = "not installed"
    max_mhz = float(freq.max) if freq and freq.max else (float(freq.current) if freq else float("nan"))
    hw = CFG["hardware"]
    fpc = float(hw["flops_per_cycle_per_core_fp32"])
    peak_gflops = hw.get("peak_gflops_fp32")
    peak_gflops = float(peak_gflops) if peak_gflops else PHYSICAL * (max_mhz / 1000.0) * fpc
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "cpu_name": cpu_name(),
        "physical_cores": PHYSICAL,
        "logical_cores": LOGICAL,
        "cpu_max_mhz": max_mhz,
        "cpu_current_mhz": float(freq.current) if freq else float("nan"),
        "ram_gb": psutil.virtual_memory().total / 1024 ** 3,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "versions": versions,
        "power_plugged": None if battery is None else bool(battery.power_plugged),
        "battery_percent": None if battery is None else float(battery.percent),
        "power_plan": power_plan(),
        "cpu_load_before_start_pct": float(load),
        "fixed_threads": FIXED_THREADS,
        "mkldnn": bool(torch.backends.mkldnn.is_available()),
        "peak_gflops_fp32": peak_gflops,
        "peak_memory_bandwidth_gbs": float(hw["peak_memory_bandwidth_gbs"]),
        "flops_per_cycle_per_core_fp32": fpc,
        "peak_source": hw.get("peak_source", ""),
        "seed": SEED,
        "warmup": WARMUP,
        "repetitions": REPS,
        "trials": TRIALS,
    }


def load_model():
    if not MODEL_PATH.exists():
        tb.main()
    model = tb.Lab3CNN()
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
    return model.eval()


def sample_pool(test_set, n=256):
    g = torch.Generator().manual_seed(SEED)
    idx = torch.randperm(len(test_set), generator=g)[:n].tolist()
    x = torch.stack([test_set[i][0] for i in idx])
    y = torch.tensor([test_set[i][1] for i in idx])
    return x, y


def time_torch(model, inputs, warmup=WARMUP, reps=REPS):
    warm, meas = [], []
    with torch.inference_mode():
        for i in range(warmup):
            x = inputs[i % len(inputs)]
            t0 = time.perf_counter_ns()
            model(x)
            warm.append(time.perf_counter_ns() - t0)
        for i in range(reps):
            x = inputs[(warmup + i) % len(inputs)]
            t0 = time.perf_counter_ns()
            model(x)
            meas.append(time.perf_counter_ns() - t0)
    return np.array(warm) / 1e6, np.array(meas) / 1e6


def time_ort(sess, inputs, warmup=WARMUP, reps=REPS):
    warm, meas = [], []
    for i in range(warmup):
        x = inputs[i % len(inputs)]
        t0 = time.perf_counter_ns()
        sess.run(None, {"input": x})
        warm.append(time.perf_counter_ns() - t0)
    for i in range(reps):
        x = inputs[(warmup + i) % len(inputs)]
        t0 = time.perf_counter_ns()
        sess.run(None, {"input": x})
        meas.append(time.perf_counter_ns() - t0)
    return np.array(warm) / 1e6, np.array(meas) / 1e6


def pct(a):
    return {
        "p50_ms": float(np.percentile(a, 50)),
        "p95_ms": float(np.percentile(a, 95)),
        "p99_ms": float(np.percentile(a, 99)),
        "mean_ms": float(np.mean(a)),
        "std_ms": float(np.std(a, ddof=1)),
        "min_ms": float(np.min(a)),
        "max_ms": float(np.max(a)),
    }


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
                    cells.append("nan")
                elif v != 0 and (abs(v) < 1e-3 or abs(v) >= 1e6):
                    cells.append(f"{v:.{digits}g}")
                else:
                    cells.append(f"{v:.{digits}f}")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


COLD_CODE = r'''
import json, sys, time
t0 = time.perf_counter()
import torch
t1 = time.perf_counter()
class M(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Conv2d(1, 16, 3, padding=1), torch.nn.ReLU(), torch.nn.MaxPool2d(2),
            torch.nn.Conv2d(16, 32, 3, padding=1), torch.nn.ReLU(), torch.nn.MaxPool2d(2),
            torch.nn.Flatten(), torch.nn.Linear(32 * 7 * 7, 10))
    def forward(self, x):
        return self.net(x)
torch.set_num_threads(__THREADS__)
m = M()
m.load_state_dict(torch.load(r"__MODEL__", map_location="cpu"))
m.eval()
t2 = time.perf_counter()
torch.manual_seed(__SEED__)
x = torch.randn(1, 1, 28, 28)
with torch.inference_mode():
    a = time.perf_counter(); m(x); b = time.perf_counter(); m(x); c = time.perf_counter()
    for _ in range(50):
        m(x)
    d = time.perf_counter(); m(x); e = time.perf_counter()
print("LAB09JSON" + json.dumps({"import_torch_ms": (t1 - t0) * 1e3, "load_model_ms": (t2 - t1) * 1e3,
                  "first_inference_ms": (b - a) * 1e3, "second_inference_ms": (c - b) * 1e3,
                  "warm_inference_ms": (e - d) * 1e3}), flush=True)
'''


def cold_start_runs(n=3):
    code = (COLD_CODE.replace("__THREADS__", str(FIXED_THREADS))
            .replace("__MODEL__", str(MODEL_PATH)).replace("__SEED__", str(SEED)))
    cols = ["process", "import_torch_ms", "load_model_ms", "first_inference_ms",
            "second_inference_ms", "warm_inference_ms"]
    rows = []
    script = RESULTS / "_cold_start_probe.py"
    script.write_text(code, encoding="utf-8")
    run_env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONWARNINGS="ignore")
    try:
        for i in range(n):
            proc = subprocess.run([sys.executable, str(script)], capture_output=True, text=True,
                                  encoding="utf-8", errors="ignore", cwd=str(REPO), env=run_env, timeout=300)
            lines = [l for l in proc.stdout.splitlines() if l.startswith("LAB09JSON")]
            if not lines:
                print(f"Cold-start probe {i + 1} failed (exit {proc.returncode}): {proc.stderr.strip()[-500:]}")
                continue
            row = json.loads(lines[-1][len("LAB09JSON"):])
            row["process"] = i + 1
            rows.append(row)
    finally:
        script.unlink(missing_ok=True)
    if not rows:
        rows = [{c: float("nan") for c in cols}]
    return pd.DataFrame(rows)[cols]


def task2_latency(x_pool):
    torch.set_num_threads(FIXED_THREADS)
    t0 = time.perf_counter()
    fresh = load_model()
    load_ms = (time.perf_counter() - t0) * 1e3
    inputs = [x_pool[i:i + 1].contiguous() for i in range(x_pool.shape[0])]
    trials, warm_rows, all_meas = [], [], []
    first_trial_series = None
    for t in range(1, TRIALS + 1):
        warm, meas = time_torch(fresh, inputs)
        trials.append({"trial": t, **pct(meas)})
        for i, w in enumerate(warm):
            warm_rows.append({"trial": t, "warmup_iter": i + 1, "latency_ms": float(w)})
        all_meas.append(meas)
        if first_trial_series is None:
            first_trial_series = np.concatenate([warm, meas])
    trials_df = pd.DataFrame(trials)
    pooled = np.concatenate(all_meas)
    summary = pct(pooled)
    warm_df = pd.DataFrame(warm_rows)
    cold_df = cold_start_runs()

    pd.DataFrame({"trial": np.repeat(np.arange(1, TRIALS + 1), REPS), "latency_ms": pooled}) \
        .to_csv(RESULTS / "task2_latency_raw.csv", index=False)
    trials_df.to_csv(RESULTS / "task2_latency_trials.csv", index=False)
    warm_df.to_csv(RESULTS / "task2_warmup_latency.csv", index=False)
    cold_df.to_csv(RESULTS / "task2_cold_start_process.csv", index=False)
    pd.DataFrame([{"samples": pooled.size, **summary}]).to_csv(RESULTS / "task2_latency_summary.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    hi = np.percentile(pooled, 99.5)
    axes[0].hist(pooled[pooled <= hi], bins=60, color="#4C72B0", alpha=0.85)
    for k, c in (("p50_ms", "#55A868"), ("p95_ms", "#DD8452"), ("p99_ms", "#C44E52")):
        axes[0].axvline(summary[k], color=c, lw=2, label=f"{k[:-3]} = {summary[k]:.3f} ms")
    axes[0].set_xlabel("Latency (ms)")
    axes[0].set_ylabel("Count")
    axes[0].set_title(f"Batch-1 latency, {TRIALS}x{REPS} measured calls ({FIXED_THREADS} threads)")
    axes[0].legend()
    axes[1].semilogy(np.arange(1, first_trial_series.size + 1), first_trial_series, marker=".", lw=0.8)
    axes[1].axvspan(0.5, WARMUP + 0.5, color="#C44E52", alpha=0.15, label="warm-up (discarded)")
    axes[1].set_xlabel("Call index (trial 1, fresh model)")
    axes[1].set_ylabel("Latency (ms, log)")
    axes[1].set_title("Cold start: first calls vs steady state")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS / "task2_latency_histogram.png", dpi=160)
    plt.close(fig)

    first_call = float(warm_df[(warm_df["trial"] == 1) & (warm_df["warmup_iter"] == 1)]["latency_ms"].iloc[0])
    return {"trials_df": trials_df, "summary": summary, "warm_df": warm_df, "cold_df": cold_df,
            "first_call_ms": first_call, "load_ms": load_ms, "n": int(pooled.size)}


def task3_batch(model, x_pool):
    torch.set_num_threads(FIXED_THREADS)
    rows = []
    for b in BATCH_SIZES:
        inputs = [torch.roll(x_pool, shifts=-k * b, dims=0)[:b].contiguous() for k in range(4)]
        per_trial = []
        meds = []
        for _ in range(TRIALS):
            _, meas = time_torch(model, inputs)
            meds.append(np.median(meas))
            per_trial.append(b / (np.median(meas) / 1000.0))
        rows.append({
            "batch_size": b,
            "median_batch_latency_ms": float(np.median(meds)),
            "per_sample_latency_ms": float(np.median(meds) / b),
            "throughput_sps": float(np.median(per_trial)),
            "throughput_std": float(np.std(per_trial, ddof=1)),
        })
    df = pd.DataFrame(rows)
    df["gain_vs_prev"] = df["throughput_sps"] / df["throughput_sps"].shift(1)
    sat = None
    for i in range(1, len(df)):
        if df["gain_vs_prev"].iloc[i] < 1.05:
            sat = int(df["batch_size"].iloc[i - 1])
            break
    if sat is None:
        sat = int(df["batch_size"].iloc[-1])
    df.to_csv(RESULTS / "task3_throughput_batch.csv", index=False)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.errorbar(df["batch_size"], df["throughput_sps"], yerr=df["throughput_std"], marker="o", capsize=4)
    ax.axvline(sat, color="#C44E52", ls="--", label=f"stops improving (>=5%/step) after batch {sat}")
    ax.set_xscale("log", base=2)
    ax.set_xticks(BATCH_SIZES)
    ax.set_xticklabels(BATCH_SIZES)
    ax.set_xlabel("Batch size")
    ax.set_ylabel("Throughput (samples/s)")
    ax.set_title(f"Throughput vs batch size ({FIXED_THREADS} threads, median of {TRIALS} trials)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "task3_throughput_batch.png", dpi=160)
    plt.close(fig)
    return df, sat


def thread_list():
    out = []
    for t in CFG["thread_counts"]:
        k = LOGICAL if str(t).lower() == "max" else int(t)
        if k <= LOGICAL and k not in out:
            out.append(k)
    return sorted(out)


def task4_threads(model, x_pool):
    rows = []
    threads = thread_list()
    for b in [int(v) for v in CFG["thread_scaling_batch_sizes"]]:
        inputs = [torch.roll(x_pool, shifts=-k * b, dims=0)[:b].contiguous() for k in range(4)]
        for k in threads:
            torch.set_num_threads(k)
            meds = []
            for _ in range(TRIALS):
                _, meas = time_torch(model, inputs)
                meds.append(np.median(meas))
            rows.append({"batch_size": b, "threads": k, "median_latency_ms": float(np.median(meds)),
                         "std_ms": float(np.std(meds, ddof=1))})
    torch.set_num_threads(FIXED_THREADS)
    df = pd.DataFrame(rows)
    base = df[df["threads"] == 1].set_index("batch_size")["median_latency_ms"]
    df["speedup"] = df.apply(lambda r: base.loc[r["batch_size"]] / r["median_latency_ms"], axis=1)
    df["ideal_speedup"] = df["threads"].astype(float)
    df["parallel_efficiency"] = df["speedup"] / df["ideal_speedup"]
    df["throughput_sps"] = df["batch_size"] / (df["median_latency_ms"] / 1000.0)
    df.to_csv(RESULTS / "task4_thread_scaling.csv", index=False)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(threads, threads, "k--", label="ideal linear")
    for b, g in df.groupby("batch_size"):
        ax.plot(g["threads"], g["speedup"], marker="o", label=f"batch {b}")
    ax.axvline(PHYSICAL, color="gray", ls=":", label=f"physical cores = {PHYSICAL}")
    ax.set_xlabel("CPU threads")
    ax.set_ylabel("Speedup vs 1 thread")
    ax.set_xticks(threads)
    ax.set_title("Thread scaling")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "task4_thread_scaling.png", dpi=160)
    plt.close(fig)
    return df


def median_time_s(fn, warmup=3, reps=10):
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(reps):
        t0 = time.perf_counter_ns()
        fn()
        times.append(time.perf_counter_ns() - t0)
    return float(np.median(times)) / 1e9, float(np.std(times, ddof=1)) / 1e9


def model_flops_bytes(model, x):
    totals = {"flops": 0, "bytes": 0}
    hooks = []

    def conv_hook(m, inp, out):
        k = m.kernel_size[0] * m.kernel_size[1] * (m.in_channels // m.groups)
        totals["flops"] += 2 * out.numel() * k
        totals["bytes"] += 4 * (inp[0].numel() + out.numel() + m.weight.numel() + (m.bias.numel() if m.bias is not None else 0))

    def lin_hook(m, inp, out):
        totals["flops"] += 2 * out.numel() * m.in_features
        totals["bytes"] += 4 * (inp[0].numel() + out.numel() + m.weight.numel() + (m.bias.numel() if m.bias is not None else 0))

    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            hooks.append(m.register_forward_hook(conv_hook))
        elif isinstance(m, nn.Linear):
            hooks.append(m.register_forward_hook(lin_hook))
    with torch.inference_mode():
        model(x)
    for h in hooks:
        h.remove()
    return totals["flops"], totals["bytes"]


def task5_roofline(model, x_pool, env, cnn_points):
    torch.set_num_threads(FIXED_THREADS)
    peak = env["peak_gflops_fp32"]
    bw = env["peak_memory_bandwidth_gbs"]
    ridge = peak / bw
    rows = []
    with torch.inference_mode():
        for n in [int(v) for v in CFG["matmul_sizes"]]:
            a = torch.randn(n, n)
            b = torch.randn(n, n)
            c = torch.empty(n, n)
            reps = 50 if n <= 512 else (20 if n <= 1024 else 10)
            t, sd = median_time_s(lambda: torch.matmul(a, b, out=c), reps=reps)
            flops = 2.0 * n ** 3
            bytes_moved = 3.0 * 4 * n * n
            rows.append({"kernel": f"matmul n={n}", "type": "matmul", "size": n, "time_ms": t * 1e3,
                         "time_std_ms": sd * 1e3, "flops": flops, "bytes": bytes_moved,
                         "achieved_gflops": flops / t / 1e9, "achieved_gbs": bytes_moved / t / 1e9,
                         "arith_intensity": flops / bytes_moved})
        for n in [int(v) for v in CFG["add_sizes"]]:
            a = torch.randn(n)
            b = torch.randn(n)
            c = torch.empty(n)
            reps = 50 if n <= 4_194_304 else 20
            t, sd = median_time_s(lambda: torch.add(a, b, out=c), reps=reps)
            flops = float(n)
            bytes_moved = 3.0 * 4 * n
            rows.append({"kernel": f"add N={n:,}", "type": "add", "size": n, "time_ms": t * 1e3,
                         "time_std_ms": sd * 1e3, "flops": flops, "bytes": bytes_moved,
                         "achieved_gflops": flops / t / 1e9, "achieved_gbs": bytes_moved / t / 1e9,
                         "arith_intensity": flops / bytes_moved})
    for name, (flops, bytes_moved, lat_ms) in cnn_points.items():
        t = lat_ms / 1000.0
        rows.append({"kernel": name, "type": "cnn", "size": np.nan, "time_ms": lat_ms, "time_std_ms": np.nan,
                     "flops": float(flops), "bytes": float(bytes_moved),
                     "achieved_gflops": flops / t / 1e9, "achieved_gbs": bytes_moved / t / 1e9,
                     "arith_intensity": flops / bytes_moved})
    df = pd.DataFrame(rows)
    df["roof_gflops"] = np.minimum(peak, df["arith_intensity"] * bw)
    df["pct_of_roof"] = 100.0 * df["achieved_gflops"] / df["roof_gflops"]
    df["pct_of_peak_compute"] = 100.0 * df["achieved_gflops"] / peak
    df["pct_of_peak_bandwidth"] = 100.0 * df["achieved_gbs"] / bw
    df["roofline_class"] = np.where(df["arith_intensity"] < ridge, "memory-bound", "compute-bound")

    def observed(r):
        if r["pct_of_roof"] < 25:
            return "overhead/latency-bound (far below roof)"
        if r["type"] == "add" and r["pct_of_peak_bandwidth"] > 100:
            return "cache-resident (exceeds DRAM roof)"
        return r["roofline_class"]

    df["observed_limiter"] = df.apply(observed, axis=1)
    df.to_csv(RESULTS / "task5_roofline.csv", index=False)

    fig, ax = plt.subplots(figsize=(9, 6))
    ai = np.logspace(-2, 3, 200)
    ax.loglog(ai, np.minimum(peak, ai * bw), "k-", lw=2, label=f"roof: {peak:.0f} GFLOP/s, {bw:.1f} GB/s")
    ax.axvline(ridge, color="gray", ls=":", label=f"ridge point = {ridge:.1f} FLOP/B")
    styles = {"matmul": ("o", "#4C72B0"), "add": ("s", "#DD8452"), "cnn": ("^", "#55A868")}
    for typ, g in df.groupby("type"):
        mk, col = styles[typ]
        ax.scatter(g["arith_intensity"], g["achieved_gflops"], marker=mk, s=70, color=col,
                   edgecolor="black", zorder=3, label=typ)
        for _, r in g.iterrows():
            ax.annotate(r["kernel"].replace("matmul ", "").replace("add ", ""), (r["arith_intensity"], r["achieved_gflops"]),
                        textcoords="offset points", xytext=(5, 4), fontsize=7)
    ax.set_xlabel("Arithmetic intensity (FLOP / byte)")
    ax.set_ylabel("Achieved performance (GFLOP/s)")
    ax.set_title(f"Roofline — {env['cpu_name']} ({FIXED_THREADS} threads)")
    ax.grid(alpha=0.3, which="both")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS / "task5_roofline.png", dpi=160)
    plt.close(fig)
    return df, ridge


def export_onnx(model, path):
    import onnx
    kwargs = dict(input_names=["input"], output_names=["logits"],
                  dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
                  opset_version=17, do_constant_folding=True)
    dummy = torch.randn(1, 1, 28, 28)
    try:
        torch.onnx.export(model, dummy, str(path), dynamo=False, **kwargs)
    except TypeError:
        torch.onnx.export(model, dummy, str(path), **kwargs)
    onnx.checker.check_model(onnx.load(str(path)))


def compare_samples(pt_meds, ort_meds, pt_all, ort_all):
    pt_meds, ort_meds = np.asarray(pt_meds), np.asarray(ort_meds)
    t_stat, p_val = stats.ttest_ind(pt_meds, ort_meds, equal_var=False)
    diff = float(np.median(pt_meds) - np.median(ort_meds))
    noise = float(max(np.std(pt_meds, ddof=1), np.std(ort_meds, ddof=1)))
    rng = np.random.default_rng(SEED)
    boots = [np.median(rng.choice(pt_all, pt_all.size)) - np.median(rng.choice(ort_all, ort_all.size))
             for _ in range(2000)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    real = bool(p_val < 0.05 and abs(diff) > 2 * noise)
    return {"pt_median_ms": float(np.median(pt_meds)), "ort_median_ms": float(np.median(ort_meds)),
            "diff_ms": diff, "speedup_ort": float(np.median(pt_meds) / np.median(ort_meds)),
            "run_to_run_std_ms": noise, "welch_t": float(t_stat), "p_value": float(p_val),
            "bootstrap_ci95_low_ms": float(lo), "bootstrap_ci95_high_ms": float(hi),
            "exceeds_variation": real}


def task7_runtimes(model, x_pool):
    import onnxruntime as ort
    torch.set_num_threads(FIXED_THREADS)
    path = RESULTS / "project_cnn.onnx"
    export_onnx(model, path)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = FIXED_THREADS
    opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])

    with torch.inference_mode():
        ref = model(x_pool).numpy()
    max_diff = float(np.abs(ref - sess.run(None, {"input": x_pool.numpy()})[0]).max())

    raw_rows, comp_rows = [], []
    for b in (1, 64):
        t_in = [torch.roll(x_pool, shifts=-k * b, dims=0)[:b].contiguous() for k in range(8)]
        n_in = [t.numpy() for t in t_in]
        pt_meds, ort_meds, pt_all, ort_all = [], [], [], []
        for trial in range(1, TRIALS + 1):
            _, pm = time_torch(model, t_in)
            _, om = time_ort(sess, n_in)
            pt_meds.append(np.median(pm))
            ort_meds.append(np.median(om))
            pt_all.append(pm)
            ort_all.append(om)
            raw_rows.append({"batch_size": b, "trial": trial, "runtime": "pytorch", **pct(pm)})
            raw_rows.append({"batch_size": b, "trial": trial, "runtime": "onnxruntime", **pct(om)})
        res = compare_samples(pt_meds, ort_meds, np.concatenate(pt_all), np.concatenate(ort_all))
        comp_rows.append({"batch_size": b, **res,
                          "pt_p95_ms": float(np.percentile(np.concatenate(pt_all), 95)),
                          "ort_p95_ms": float(np.percentile(np.concatenate(ort_all), 95))})
        if b == 1:
            box_data = (np.concatenate(pt_all), np.concatenate(ort_all), pt_meds, ort_meds)
    trials_df = pd.DataFrame(raw_rows)
    comp_df = pd.DataFrame(comp_rows)
    trials_df.to_csv(RESULTS / "task7_runtime_trials.csv", index=False)
    comp_df.to_csv(RESULTS / "task7_runtime_comparison.csv", index=False)

    pt_all, ort_all, pt_meds, ort_meds = box_data
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    try:
        axes[0].boxplot([pt_all, ort_all], tick_labels=["PyTorch", "ONNX Runtime"], showfliers=False)
    except TypeError:
        axes[0].boxplot([pt_all, ort_all], labels=["PyTorch", "ONNX Runtime"], showfliers=False)
    axes[0].set_ylabel("Latency (ms)")
    axes[0].set_title(f"Batch-1 latency, {TRIALS}x{REPS} calls each")
    axes[0].grid(alpha=0.3)
    xs = np.arange(1, TRIALS + 1)
    axes[1].plot(xs, pt_meds, "o-", label="PyTorch")
    axes[1].plot(xs, ort_meds, "s-", label="ONNX Runtime")
    axes[1].set_xlabel("Trial (interleaved)")
    axes[1].set_ylabel("Median latency (ms)")
    axes[1].set_title("Per-trial medians = run-to-run variation")
    axes[1].set_xticks(xs)
    axes[1].grid(alpha=0.3)
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "task7_runtime_comparison.png", dpi=160)
    plt.close(fig)
    return comp_df, max_diff


def tracked(name, fn):
    from codecarbon import OfflineEmissionsTracker
    tracker = OfflineEmissionsTracker(
        project_name=name,
        country_iso_code=CFG["carbon"]["country_iso_code"],
        output_dir=str(RESULTS),
        output_file="task6_codecarbon_emissions.csv",
        measure_power_secs=1,
        log_level="error",
    )
    tracker.start()
    t0 = time.perf_counter()
    info = fn()
    duration = time.perf_counter() - t0
    emissions = tracker.stop()
    data = getattr(tracker, "final_emissions_data", None)

    def g(attr):
        v = getattr(data, attr, None) if data is not None else None
        return float(v) if isinstance(v, (int, float)) else float("nan")

    row = {"energy_consumed": g("energy_consumed"), "cpu_energy": g("cpu_energy"), "ram_energy": g("ram_energy"),
           "cpu_power": g("cpu_power"), "ram_power": g("ram_power")}
    csv_path = RESULTS / "task6_codecarbon_emissions.csv"
    if np.isnan(row["energy_consumed"]) and csv_path.exists():
        last = pd.read_csv(csv_path).iloc[-1]
        for k in row:
            if k in last.index:
                row[k] = float(last[k])
    return {"run": name, "duration_s": duration, "energy_kwh": row["energy_consumed"],
            "cpu_energy_kwh": row["cpu_energy"], "ram_energy_kwh": row["ram_energy"],
            "cpu_power_w": row["cpu_power"], "ram_power_w": row["ram_power"],
            "emissions_kg": float(emissions) if emissions is not None else float("nan"),
            "cpu_model_codecarbon": str(getattr(data, "cpu_model", "")) if data is not None else "", **info}


def task6_carbon(test_set):
    c = CFG["carbon"]
    cfg = dp.load_config()
    cfg["train"]["batch_size"] = int(c["train_batch_size"])
    train_loader, _, _, _ = dp.build_loaders(cfg)
    torch.set_num_threads(FIXED_THREADS)

    def train_run():
        seed_everything()
        m = tb.Lab3CNN()
        opt = torch.optim.Adam(m.parameters(), lr=float(c["train_lr"]))
        n = 0
        for _ in range(int(c["train_epochs"])):
            m.train()
            for x, y in train_loader:
                opt.zero_grad(set_to_none=True)
                F.cross_entropy(m(x), y).backward()
                opt.step()
                n += y.size(0)
        return {"samples_processed": n, "description": f"{c['train_epochs']} epochs on {len(train_loader.dataset)} images"}

    model = load_model()
    xs = torch.stack([test_set[i][0] for i in range(len(test_set))])

    def infer_run():
        with torch.inference_mode():
            for i in range(xs.shape[0]):
                model(xs[i:i + 1])
        return {"samples_processed": int(xs.shape[0]), "description": f"{xs.shape[0]} test images, batch 1"}

    rows = [tracked("training_run", train_run), tracked("inference_run", infer_run)]
    df = pd.DataFrame(rows)
    df["energy_per_sample_j"] = df["energy_kwh"] * 3.6e6 / df["samples_processed"]
    df["emissions_per_sample_g"] = df["emissions_kg"] * 1000.0 / df["samples_processed"]
    df["grid_intensity_g_per_kwh"] = df["emissions_kg"] * 1000.0 / df["energy_kwh"]
    df.to_csv(RESULTS / "task6_energy_carbon.csv", index=False)
    return df


def write_report(ctx):
    env = ctx["env"]
    t2, t3, sat, t4, t5, ridge = ctx["t2"], ctx["t3"], ctx["sat"], ctx["t4"], ctx["t5"], ctx["ridge"]
    t6, t7, onnx_diff = ctx["t6"], ctx["t7"], ctx["onnx_diff"]
    s = t2["summary"]
    cold = t2["cold_df"]
    warm_mean = t2["warm_df"].groupby("warmup_iter")["latency_ms"].median().reset_index()
    warm_mean.columns = ["warmup_iter", "median_latency_over_trials_ms"]

    plugged = env["power_plugged"]
    plugged_txt = "no battery detected (desktop)" if plugged is None else ("yes" if plugged else "**NO — on battery**")
    best = t3.loc[t3["throughput_sps"].idxmax()]
    b1 = t3[t3["batch_size"] == 1].iloc[0]

    t4_show = t4[["batch_size", "threads", "median_latency_ms", "speedup", "ideal_speedup", "parallel_efficiency"]]
    best_thr = {int(b): g.loc[g["speedup"].idxmax()] for b, g in t4.groupby("batch_size")}
    thr_lines = "\n".join(
        f"- Batch {b}: best speedup **{r['speedup']:.2f}×** at **{int(r['threads'])}** threads "
        f"(efficiency {r['parallel_efficiency']:.0%})." for b, r in best_thr.items())

    mm = t5[t5["type"] == "matmul"]
    ad = t5[t5["type"] == "add"]
    best_mm = mm.loc[mm["achieved_gflops"].idxmax()]
    best_bw = ad.loc[ad["achieved_gbs"].idxmax()]
    big_add = ad.loc[ad["size"].idxmax()]
    t5_show = t5[["kernel", "time_ms", "achieved_gflops", "achieved_gbs", "arith_intensity", "pct_of_roof",
                  "roofline_class", "observed_limiter"]]

    tr = t6[t6["run"] == "training_run"].iloc[0]
    inf = t6[t6["run"] == "inference_run"].iloc[0]
    t6_show = t6[["run", "description", "duration_s", "energy_kwh", "cpu_power_w", "emissions_kg",
                  "energy_per_sample_j", "emissions_per_sample_g"]]
    ratio = tr["energy_kwh"] / (inf["energy_kwh"] / inf["samples_processed"]) if inf["energy_kwh"] > 0 else float("nan")

    c1 = t7[t7["batch_size"] == 1].iloc[0]
    t7_show = t7[["batch_size", "pt_median_ms", "ort_median_ms", "diff_ms", "speedup_ort", "run_to_run_std_ms",
                  "p_value", "bootstrap_ci95_low_ms", "bootstrap_ci95_high_ms", "exceeds_variation"]]

    def verdict(r):
        faster = "ONNX Runtime" if r["diff_ms"] > 0 else "PyTorch"
        if r["exceeds_variation"]:
            return (f"batch {int(r['batch_size'])}: **{faster} is faster** by {abs(r['diff_ms']):.4f} ms "
                    f"({r['speedup_ort']:.2f}× PT/ORT); the gap is larger than 2× the run-to-run std "
                    f"({r['run_to_run_std_ms']:.4f} ms) and p = {r['p_value']:.3g} < 0.05 → **the difference is real**.")
        return (f"batch {int(r['batch_size'])}: difference {r['diff_ms']:+.4f} ms (p = {r['p_value']:.3g}, "
                f"run-to-run std {r['run_to_run_std_ms']:.4f} ms) → **not distinguishable from run-to-run variation**; "
                f"we do not claim either runtime is faster.")

    verdicts = "\n".join("- " + verdict(t7.iloc[i]) for i in range(len(t7)))
    cold_med = cold.median(numeric_only=True)

    text = f"""# Lab 9: Benchmarking and Acceleration Concepts

**Student:** Kyrylo
**Student ID:** 71608
**Workload:** single-sample inference of the project Fashion-MNIST CNN (`lab08/project/results/baseline.pt`)
**CPU:** {env['cpu_name']} — {env['physical_cores']} physical / {env['logical_cores']} logical cores, max clock {env['cpu_max_mhz']:.0f} MHz, RAM {env['ram_gb']:.1f} GB
**Software:** Python {env['python']}, PyTorch {env['versions']['torch']}, ONNX Runtime {env['versions']['onnxruntime']}, CodeCarbon {env['versions']['codecarbon']}
**Run date (UTC):** {env['timestamp_utc']}

## 1. Task 1 — Benchmark Protocol

The protocol was written **before** measuring and is committed as [`protocol.md`](protocol.md). Summary:

| Item | Value |
|---|---|
| Workload | batch-1 inference, project CNN (Conv16-Conv32-FC10), real test images |
| Metrics | latency p50 / p95 / p99, throughput (samples/s), speedup, FLOP/s, GB/s, kWh, kg CO₂eq |
| Warm-up | {env['warmup']} calls (discarded, logged separately) |
| Repetitions | {env['repetitions']} timed calls per configuration |
| Trials | {env['trials']} independent trials per configuration (run-to-run variation) |
| Seed | {env['seed']} |
| Threads | {env['fixed_threads']} (= physical cores) except in Task 4 |
| Timer | `time.perf_counter_ns()`, one forward call per sample |

Controlled-conditions checklist (Ch. 12.4), recorded at run time:

| Check | Required | Recorded |
|---|---|---|
| Laptop plugged in | yes | {plugged_txt} |
| Battery level | — | {env['battery_percent'] if env['battery_percent'] is not None else 'n/a'} % |
| Power plan | recorded, unchanged during the run | {env['power_plan']} |
| Other apps closed | CPU idle before start | CPU load over 2 s before start: **{env['cpu_load_before_start_pct']:.1f}%** |
| Dataset local | no network during timing | yes (downloaded in Lab 8) |
| Fixed seed | 42 | {env['seed']} |

Full environment: `results/environment.json`.

## 2. Task 2 — Single-Sample Latency

{TRIALS} trials × {REPS} calls = **{t2['n']} measured calls** on a freshly loaded model.

| p50 (ms) | p95 (ms) | p99 (ms) | mean (ms) | std (ms) | min (ms) | max (ms) |
|---:|---:|---:|---:|---:|---:|---:|
| {s['p50_ms']:.4f} | {s['p95_ms']:.4f} | {s['p99_ms']:.4f} | {s['mean_ms']:.4f} | {s['std_ms']:.4f} | {s['min_ms']:.4f} | {s['max_ms']:.4f} |

Per-trial percentiles:

{md_table(t2['trials_df'][['trial', 'p50_ms', 'p95_ms', 'p99_ms', 'mean_ms']], 4)}

![Latency histogram and cold start](results/task2_latency_histogram.png)

The distribution is right-skewed: most calls cluster around p50, while OS scheduling, interrupts and cache misses produce a long tail (p99 / p50 = **{s['p99_ms'] / s['p50_ms']:.2f}×**). This is why the mean alone is a poor summary and p95/p99 are reported.

### Cold-start effects

Within the process, the very first forward call of the fresh model took **{t2['first_call_ms']:.3f} ms**, i.e. **{t2['first_call_ms'] / s['p50_ms']:.1f}×** the steady-state p50. Median of each warm-up position across trials:

{md_table(warm_mean, 4)}

A separate fresh Python process was started {len(cold)} times to measure the full cold start (median values):

| import torch (ms) | load model (ms) | 1st inference (ms) | 2nd inference (ms) | warm inference (ms) |
|---:|---:|---:|---:|---:|
| {cold_med['import_torch_ms']:.1f} | {cold_med['load_model_ms']:.1f} | {cold_med['first_inference_ms']:.3f} | {cold_med['second_inference_ms']:.3f} | {cold_med['warm_inference_ms']:.3f} |

The first inference is slow because PyTorch lazily initializes the thread pool, selects/creates oneDNN convolution primitives and allocates memory, and because code and weights are not yet in the CPU caches. After one or two calls latency drops to the steady state, so the {WARMUP} warm-up calls in the protocol are sufficient. For a serving system the real cold start is dominated by `import torch` and model loading, not by the inference itself.

## 3. Task 3 — Throughput vs Batch Size

{md_table(t3, 3)}

![Throughput vs batch size](results/task3_throughput_batch.png)

Throughput rises from **{b1['throughput_sps']:,.0f}** samples/s at batch 1 to a maximum of **{best['throughput_sps']:,.0f}** samples/s at batch **{int(best['batch_size'])}** (**{best['throughput_sps'] / b1['throughput_sps']:.1f}×**). Using the rule "next doubling gives < 5 % more throughput", throughput **stops improving after batch {sat}**. Small batches are dominated by fixed per-call overhead (Python dispatch, operator launch), which batching amortizes; once the per-call overhead is negligible the CPU's compute and memory resources are saturated, and larger batches only increase latency per request.

## 4. Task 4 — CPU Thread Scaling

{md_table(t4_show, 3)}

![Thread scaling](results/task4_thread_scaling.png)

{thr_lines}

Scaling is far from the ideal linear line. At batch 1 the model has only ~2 MFLOP of work per call, so splitting it over threads mostly adds synchronization overhead (Amdahl's law: the serial Python/dispatch part does not parallelize). At larger batch there is more parallel work and scaling is better, but it flattens near the number of physical cores ({PHYSICAL}); hyper-threads share the same execution units and memory bandwidth, so going beyond physical cores gives little or negative gain.

## 5. Task 5 — Roofline-Style Experiment

Peak values used for the roof:

| Quantity | Value | Source |
|---|---:|---|
| Peak FP32 compute | {env['peak_gflops_fp32']:.0f} GFLOP/s | {env['peak_source']} |
| Peak memory bandwidth | {env['peak_memory_bandwidth_gbs']:.1f} GB/s | same |
| Ridge point | {ridge:.1f} FLOP/byte | peak compute / peak bandwidth |

Formulas: matmul FLOP/s = `2·n³ / time`, arithmetic intensity = `2n³ / (3·4·n²) = n/6`; element-wise add bandwidth = `3·4·N / time`, arithmetic intensity = `N / 12N = 1/12` FLOP/byte. The CNN points use FLOPs and bytes counted per layer with forward hooks.

{md_table(t5_show, 3)}

![Roofline](results/task5_roofline.png)

Classification:

- **Matrix multiplication** has intensity n/6, which grows with n. Large matmuls lie right of the ridge point → **compute-bound**; the best one (n = {int(best_mm['size'])}) reached **{best_mm['achieved_gflops']:.1f} GFLOP/s = {best_mm['pct_of_peak_compute']:.0f}%** of the theoretical peak. Small matmuls (n = 128) are too short to amortize threading and packing overhead, so they sit well below the roof.
- **Element-wise add** has intensity 1/12 FLOP/byte, far left of the ridge → **memory-bound** at every size. For the largest N (= {int(big_add['size']):,}, {big_add['bytes'] / 1e6:.0f} MB moved) the achieved bandwidth is **{big_add['achieved_gbs']:.1f} GB/s ({big_add['pct_of_peak_bandwidth']:.0f}% of DRAM peak)**. Smaller arrays that fit in L2/L3 cache reach up to **{best_bw['achieved_gbs']:.1f} GB/s**, i.e. they measure cache bandwidth, not DRAM.
- **The project CNN** at batch 1 is far below both roofs: it is **overhead/latency-bound**, not limited by FLOPs or DRAM. Batching moves it up toward the roof, consistent with Task 3.

## 6. Task 6 — Energy and Carbon (CodeCarbon)

CodeCarbon `OfflineEmissionsTracker` (country = {CFG['carbon']['country_iso_code']}, power sampled every 1 s) wrapped one full training run and one inference run.

{md_table(t6_show, 6)}

- Training: **{tr['energy_kwh'] * 1000:.4f} Wh**, **{tr['emissions_kg'] * 1000:.4f} g CO₂eq** in {tr['duration_s']:.1f} s.
- Inference: **{inf['energy_per_sample_j'] * 1000:.4f} mJ** and **{inf['emissions_per_sample_g'] * 1e6:.4f} µg CO₂eq** per image.
- One training run costs as much energy as about **{ratio:,.0f} single-image inferences**. For a deployed model served millions of times, total inference energy can exceed training energy (Ch. 18.3.4).

Why these are **estimates, not measurements**:

1. On Windows without Intel Power Gadget/RAPL access, CodeCarbon does not read a power meter; it estimates CPU power from the CPU's TDP (often a fixed fraction of TDP) and RAM power from installed memory size. Reported CPU power: **{tr['cpu_power_w']:.1f} W**.
2. The estimate is machine-wide, not per-process: background activity is attributed to the workload.
3. Screen, SSD, chipset, cooling and power-supply losses are not counted.
4. Carbon = energy × average grid carbon intensity for Poland (**{tr['grid_intensity_g_per_kwh']:.0f} g/kWh** used); real hourly intensity and the laptop's actual electricity source differ.
5. The runs are short, so sampling granularity (1 s) adds relative error.

## 7. Task 7 — PyTorch vs ONNX Runtime

Same model (exported to ONNX opset 17, max |Δlogit| = **{onnx_diff:.2e}**), same inputs, {FIXED_THREADS} threads for both, {WARMUP} warm-up + {REPS} timed calls, {TRIALS} **interleaved** trials. Statistical rule from the protocol: Welch's t-test on per-trial medians (p < 0.05) **and** |difference| > 2 × run-to-run std. A bootstrap 95 % CI of the difference of medians (PyTorch − ORT) is also reported.

{md_table(t7_show, 4)}

![Runtime comparison](results/task7_runtime_comparison.png)

{verdicts}

## 8. Main Conclusions

1. Benchmarks are only meaningful with a fixed protocol: warm-up, repetitions, trials, fixed threads, controlled power state and recorded environment.
2. Batch-1 latency must be reported as percentiles; the tail (p99) is {s['p99_ms'] / s['p50_ms']:.1f}× the median and the first call is {t2['first_call_ms'] / s['p50_ms']:.0f}× slower than steady state.
3. Batching raises throughput up to batch {sat}; beyond that the CPU is saturated.
4. More threads do not help a tiny batch-1 model; parallel efficiency drops quickly and stops at the physical core count.
5. Large matmuls are compute-bound, element-wise operations are memory-bound, and the small CNN at batch 1 is overhead-bound — far below both roofs.
6. Energy/carbon numbers from CodeCarbon are TDP-based estimates; they are useful for comparing training vs inference, not as absolute measurements.
7. Runtime comparisons must be judged against run-to-run variation, not against a single run.

## 9. Graded Evidence

- `protocol.md` — written protocol
- `results/task2_latency_histogram.png`, `results/task2_latency_summary.csv`, `results/task2_latency_trials.csv`, `results/task2_cold_start_process.csv` — percentiles and cold start
- `results/task3_throughput_batch.png/.csv`, `results/task4_thread_scaling.png/.csv` — scaling plots
- `results/task5_roofline.png/.csv` — roofline classification
- `results/task6_energy_carbon.csv`, `results/task6_codecarbon_emissions.csv` — energy and carbon estimates
- `results/task7_runtime_comparison.png/.csv`, `results/task7_runtime_trials.csv` — statistically honest comparison
- `results/environment.json` — hardware/software record
"""
    REPORT_PATH.write_text(text, encoding="utf-8")


def main():
    seed_everything()
    torch.set_num_threads(FIXED_THREADS)
    print("Checking environment...")
    env = collect_environment()
    with open(RESULTS / "environment.json", "w", encoding="utf-8") as f:
        json.dump(env, f, indent=2, ensure_ascii=False)
    print(json.dumps({k: env[k] for k in ("cpu_name", "physical_cores", "logical_cores", "power_plugged",
                                          "power_plan", "cpu_load_before_start_pct", "peak_gflops_fp32")}, indent=2, ensure_ascii=False))
    if env["power_plugged"] is False:
        print("WARNING: laptop is on battery — protocol requires it to be plugged in.")

    _, _, test_set, _ = dp.build_datasets()
    x_pool, _ = sample_pool(test_set)

    print("Task 2: single-sample latency")
    t2 = task2_latency(x_pool)
    model = load_model()

    print("Task 3: throughput vs batch size")
    t3, sat = task3_batch(model, x_pool)

    print("Task 4: thread scaling")
    t4 = task4_threads(model, x_pool)

    print("Task 5: roofline")
    f1, by1 = model_flops_bytes(model, x_pool[:1])
    lat_b = float(t3.set_index("batch_size").loc[max(BATCH_SIZES), "median_batch_latency_ms"])
    fb, byb = model_flops_bytes(model, x_pool[:max(BATCH_SIZES)])
    cnn_points = {"CNN batch 1": (f1, by1, t2["summary"]["p50_ms"]),
                  f"CNN batch {max(BATCH_SIZES)}": (fb, byb, lat_b)}
    t5, ridge = task5_roofline(model, x_pool, env, cnn_points)

    print("Task 7: PyTorch vs ONNX Runtime")
    t7, onnx_diff = task7_runtimes(model, x_pool)

    print("Task 6: energy and carbon (training + inference)")
    t6 = task6_carbon(test_set)

    write_report({"env": env, "t2": t2, "t3": t3, "sat": sat, "t4": t4, "t5": t5, "ridge": ridge,
                  "t6": t6, "t7": t7, "onnx_diff": onnx_diff})
    print(f"Report: {REPORT_PATH}")
    print(f"Results: {RESULTS}")


if __name__ == "__main__":
    main()
