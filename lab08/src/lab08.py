import copy
import json
import platform
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset, TensorDataset, random_split
from torchvision import datasets, transforms

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent if HERE.name.lower() == "src" else HERE
REPO = ROOT.parent
RESULTS = ROOT / "results"
DATA_DIR = ROOT / "data"
REPORT_PATH = ROOT / "report.md"
LAB07_SRC = REPO / "lab07" / "src"
LAB07_RESULTS = REPO / "lab07" / "results"
PROJECT_SRC = ROOT / "project" / "src"
PROJECT_RESULTS = ROOT / "project" / "results"
RESULTS.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(LAB07_SRC))
import lab07 as L7

SEED = 42
BATCH_SIZE = 256
EVAL_BATCH_SIZE = 512
NUM_WORKERS = 2
CALIB_SIZE = 500
CALIB_BATCH = 50
BITS = [8, 4, 2]
MANUAL_TENSOR = "conv3.weight"
STRUCTURED_RATIO = 0.25
LATENCY_THREADS = 1
LATENCY_RUNS = 300
LATENCY_WARMUP = 50
ONNX_OPSET = 17
ONNX_ATOL = 1e-4
MEAN, STD = 0.2860, 0.3530


def seed_everything(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_backend():
    machine = platform.machine().lower()
    supported = list(torch.backends.quantized.supported_engines)
    is_arm = machine in ("arm64", "aarch64") or machine.startswith("arm")
    preferred = "qnnpack" if is_arm else "fbgemm"
    if preferred not in supported:
        fallback = [e for e in ("x86", "fbgemm", "qnnpack", "onednn") if e in supported]
        if not fallback:
            raise RuntimeError(f"No quantized engine available, supported={supported}")
        preferred = fallback[0]
    torch.backends.quantized.engine = preferred
    info = {
        "backend": preferred,
        "machine": platform.machine(),
        "processor": platform.processor() or "unknown",
        "platform": platform.platform(),
        "supported_engines": ", ".join(supported),
        "torch": torch.__version__,
        "latency_threads": LATENCY_THREADS,
    }
    return preferred, info


def build_loaders():
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((MEAN,), (STD,))])
    full_train = datasets.FashionMNIST(DATA_DIR, train=True, download=True, transform=transform)
    test_set = datasets.FashionMNIST(DATA_DIR, train=False, download=True, transform=transform)
    generator = torch.Generator().manual_seed(SEED)
    train_set, val_set = random_split(full_train, [55000, 5000], generator=generator)
    kw = {"num_workers": NUM_WORKERS, "persistent_workers": NUM_WORKERS > 0, "worker_init_fn": L7.worker_init_fn}
    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True, **kw)
    val_loader = DataLoader(val_set, batch_size=EVAL_BATCH_SIZE, shuffle=False, **kw)
    test_loader = DataLoader(test_set, batch_size=EVAL_BATCH_SIZE, shuffle=False, **kw)
    return train_set, train_loader, val_loader, test_loader


def calibration_sets(train_set):
    g = torch.Generator().manual_seed(SEED)
    idx = torch.randperm(len(train_set), generator=g)[:CALIB_SIZE].tolist()
    representative = Subset(train_set, idx)

    base_targets = train_set.dataset.targets[torch.tensor(train_set.indices)]
    one_class = torch.nonzero(base_targets == 1).flatten()[:CALIB_SIZE].tolist()
    single_class = Subset(train_set, one_class)

    noise = TensorDataset(torch.randn(CALIB_SIZE, 1, 28, 28, generator=g) * 3.0,
                          torch.zeros(CALIB_SIZE, dtype=torch.long))

    tiny = Subset(train_set, idx[:10])

    def mk(ds):
        return DataLoader(ds, batch_size=CALIB_BATCH, shuffle=False, num_workers=0)

    return {
        "random_train_500": (mk(representative), "500 random training images (required setting)"),
        "single_class_500": (mk(single_class), "500 training images of one class (Trouser)"),
        "gaussian_noise_500": (mk(noise), "500 synthetic N(0, 3^2) noise images"),
        "random_train_10": (mk(tiny), "only 10 random training images"),
    }, idx


def evaluate_cpu(model, loader):
    _, acc = L7.evaluate(model.cpu().eval(), loader, torch.device("cpu"))
    return acc


def size_mb(model, name):
    return L7.state_size_mb(model, RESULTS / f"{name}.pt")


def cpu_latency_ms(model, runs=LATENCY_RUNS, warmup=LATENCY_WARMUP):
    model = model.cpu().eval()
    x = torch.randn(1, 1, 28, 28)
    prev = torch.get_num_threads()
    torch.set_num_threads(LATENCY_THREADS)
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
                cells.append(f"{v:.{digits}g}" if (abs(v) < 1e-3 and v != 0) else f"{v:.{digits}f}")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _load_state(paths):
    for p in paths:
        if p.exists():
            return torch.load(p, map_location="cpu"), p
    return None, None


def get_baseline(train_loader, val_loader, device):
    sd, src = _load_state([LAB07_RESULTS / "task1_baseline.pt", RESULTS / "cache_baseline_fp32.pt"])
    model = L7.OversizedCNN()
    if sd is not None:
        model.load_state_dict(sd)
        return model.cpu().eval(), f"loaded `{src.relative_to(REPO).as_posix()}`"
    seed_everything()
    L7.train_model(model, train_loader, val_loader, device, L7.BASELINE_EPOCHS, L7.LR_BASELINE, "baseline")
    model.cpu().eval()
    torch.save(model.state_dict(), RESULTS / "cache_baseline_fp32.pt")
    return model, f"retrained with Lab 7 recipe ({L7.BASELINE_EPOCHS} epochs)"


def get_structured(baseline, train_loader, val_loader, device):
    tag = str(STRUCTURED_RATIO).replace(".", "_")
    sd, src = _load_state([LAB07_RESULTS / f"task2_structured_{tag}.pt", RESULTS / f"cache_structured_{tag}.pt"])
    if sd is not None:
        channels = tuple(int(sd[f"conv{i}.weight"].shape[0]) for i in range(1, 5))
        model = L7.OversizedCNN(channels=channels, hidden=int(sd["fc1.weight"].shape[0]))
        model.load_state_dict(sd)
        return model.cpu().eval(), f"loaded `{src.relative_to(REPO).as_posix()}`"
    seed_everything()
    model = L7.build_structured_pruned(baseline, STRUCTURED_RATIO)
    L7.train_model(model, train_loader, val_loader, device, L7.PRUNE_FINETUNE_EPOCHS, L7.LR_FINETUNE,
                   f"structured {STRUCTURED_RATIO}")
    model.cpu().eval()
    torch.save(model.state_dict(), RESULTS / f"cache_structured_{tag}.pt")
    return model, f"rebuilt (L2 filter pruning r={STRUCTURED_RATIO}) + {L7.PRUNE_FINETUNE_EPOCHS} fine-tune epochs"


def get_student(baseline, train_loader, val_loader, device):
    sd, src = _load_state([LAB07_RESULTS / "task4_student_distilled.pt", RESULTS / "cache_student_distilled.pt"])
    model = L7.StudentCNN()
    if sd is not None:
        model.load_state_dict(sd)
        return model.cpu().eval(), f"loaded `{src.relative_to(REPO).as_posix()}`"
    seed_everything()
    teacher = copy.deepcopy(baseline)
    L7.train_model(model, train_loader, val_loader, device, L7.STUDENT_EPOCHS, L7.LR_STUDENT,
                   "student distilled", teacher=teacher)
    model.cpu().eval()
    torch.save(model.state_dict(), RESULTS / "cache_student_distilled.pt")
    return model, f"retrained with KD (T={L7.T}, alpha={L7.ALPHA}, {L7.STUDENT_EPOCHS} epochs)"


def quantize_symmetric(w, bits, per_channel):
    qmax = 2 ** (bits - 1) - 1
    if per_channel:
        dims = tuple(range(1, w.ndim))
        max_abs = w.abs().amax(dim=dims, keepdim=True)
    else:
        max_abs = w.abs().max()
    scale = torch.clamp(max_abs / qmax, min=1e-12)
    q = torch.clamp(torch.round(w / scale), -qmax, qmax).to(torch.int8)
    w_hat = q.float() * scale
    return q, scale, w_hat


def quant_error_stats(w, w_hat, q):
    err = w - w_hat
    mse = float(err.pow(2).mean())
    signal = float(w.pow(2).mean())
    return {
        "mse": mse,
        "rmse": mse ** 0.5,
        "max_abs_error": float(err.abs().max()),
        "sqnr_db": 10.0 * np.log10(signal / mse) if mse > 0 else float("inf"),
        "levels_used": int(torch.unique(q).numel()),
        "zero_fraction": float((q == 0).float().mean()),
    }


def fake_quantize_model(model, bits, per_channel):
    m = copy.deepcopy(model).cpu().eval()
    with torch.no_grad():
        for module in m.modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                _, _, w_hat = quantize_symmetric(module.weight.data, bits, per_channel)
                module.weight.copy_(w_hat)
    return m


def task1_manual(baseline, test_loader):
    w = dict(baseline.named_parameters())[MANUAL_TENSOR].detach().cpu().float()
    rows = []
    for bits in BITS:
        for per_channel in (False, True):
            q, scale, w_hat = quantize_symmetric(w, bits, per_channel)
            stats = quant_error_stats(w, w_hat, q)
            rows.append({
                "tensor": MANUAL_TENSOR,
                "shape": "x".join(str(s) for s in w.shape),
                "bits": bits,
                "granularity": "per-channel" if per_channel else "per-tensor",
                "qmax": 2 ** (bits - 1) - 1,
                "scale": float(scale.mean()),
                **stats,
            })
    manual_df = pd.DataFrame(rows)
    manual_df.to_csv(RESULTS / "task1_manual_quantization.csv", index=False)

    q, scale, w_hat = quantize_symmetric(w, 8, False)
    flat_w, flat_q, flat_h = w.flatten()[:8], q.flatten()[:8], w_hat.flatten()[:8]
    example_df = pd.DataFrame({
        "w_fp32": flat_w.numpy(),
        "w_div_scale": (flat_w / scale).numpy(),
        "q_int8": flat_q.numpy().astype(int),
        "w_dequant": flat_h.numpy(),
        "abs_error": (flat_w - flat_h).abs().numpy(),
    })
    example_df.to_csv(RESULTS / "task1_int8_worked_example.csv", index=False)

    acc_rows = [{"bits": 32, "granularity": "fp32", "test_accuracy": evaluate_cpu(baseline, test_loader)}]
    for bits in BITS:
        for per_channel in (False, True):
            m = fake_quantize_model(baseline, bits, per_channel)
            acc_rows.append({"bits": bits, "granularity": "per-channel" if per_channel else "per-tensor",
                             "test_accuracy": evaluate_cpu(m, test_loader)})
    acc_df = pd.DataFrame(acc_rows)
    acc_df.to_csv(RESULTS / "task1_weight_only_model_accuracy.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for gran, marker in (("per-tensor", "o"), ("per-channel", "s")):
        sub = manual_df[manual_df["granularity"] == gran]
        axes[0].semilogy(sub["bits"], sub["mse"], marker=marker, label=gran)
    axes[0].set_xticks(BITS)
    axes[0].invert_xaxis()
    axes[0].set_xlabel("Bit width")
    axes[0].set_ylabel("MSE (log)")
    axes[0].set_title(f"Reconstruction MSE of {MANUAL_TENSOR}")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    _, s4, _ = quantize_symmetric(w, 4, False)
    axes[1].hist(w.flatten().numpy(), bins=150, color="#4C72B0", alpha=0.85)
    for k in range(-7, 8):
        axes[1].axvline(float(k * s4), color="#C44E52", lw=0.6, alpha=0.7)
    axes[1].set_title("Weight distribution with per-tensor int4 levels")
    axes[1].set_xlabel("Weight value")
    axes[1].set_ylabel("Count")

    ch_max = w.abs().flatten(1).amax(1).numpy()
    axes[2].bar(np.arange(len(ch_max)), np.sort(ch_max)[::-1], color="#55A868")
    axes[2].axhline(float(w.abs().max()), color="#C44E52", ls="--", label="per-tensor max|W|")
    axes[2].set_title("max|W| per output channel (sorted)")
    axes[2].set_xlabel("Output channel")
    axes[2].set_ylabel("max |W|")
    axes[2].legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "task1_manual_quantization.png", dpi=160)
    plt.close(fig)

    spread = float(ch_max.max() / max(ch_max.min(), 1e-12))
    return manual_df, example_df, acc_df, spread


def dynamic_quantize(model):
    from torch.ao.quantization import quantize_dynamic
    return quantize_dynamic(copy.deepcopy(model).cpu().eval(), {nn.Linear}, dtype=torch.qint8)


def static_quantize(model, calib_loader, backend):
    from torch.ao.quantization import get_default_qconfig_mapping
    from torch.ao.quantization.quantize_fx import convert_fx, prepare_fx

    m = copy.deepcopy(model).cpu().eval()
    qconfig_mapping = get_default_qconfig_mapping(backend)
    prepared = prepare_fx(m, qconfig_mapping, (torch.randn(1, 1, 28, 28),))
    with torch.no_grad():
        for x, _ in calib_loader:
            prepared(x)
    return convert_fx(prepared)


def measure_variant(name, model, test_loader, family, technique, source=""):
    acc = evaluate_cpu(model, test_loader)
    return {
        "variant": name,
        "family": family,
        "technique": technique,
        "test_accuracy": acc,
        "size_mb": size_mb(model, name),
        "latency_ms": cpu_latency_ms(model),
        "params": int(sum(p.numel() for p in model.parameters())) if family != "quantized" else np.nan,
        "source": source,
    }


def export_onnx(model, path):
    import onnx

    model = model.cpu().eval()
    dummy = torch.randn(1, 1, 28, 28)
    kwargs = dict(input_names=["input"], output_names=["logits"],
                  dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
                  opset_version=ONNX_OPSET, do_constant_folding=True)
    try:
        torch.onnx.export(model, dummy, str(path), dynamo=False, **kwargs)
    except TypeError:
        torch.onnx.export(model, dummy, str(path), **kwargs)
    onnx.checker.check_model(onnx.load(str(path)))


def ort_session(path):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = LATENCY_THREADS
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])


def ort_latency_ms(sess, runs=LATENCY_RUNS, warmup=LATENCY_WARMUP):
    x = np.random.randn(1, 1, 28, 28).astype(np.float32)
    for _ in range(warmup):
        sess.run(None, {"input": x})
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        sess.run(None, {"input": x})
        times.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(times))


def task4_onnx(models, test_loader):
    import onnxruntime as ort

    rows = []
    for name, model in models.items():
        path = RESULTS / f"{name}.onnx"
        export_onnx(model, path)
        sess = ort_session(path)
        max_diff, mean_diff, correct, total, agree = 0.0, 0.0, 0, 0, 0
        with torch.inference_mode():
            for x, y in test_loader:
                ref = model(x).numpy()
                out = sess.run(None, {"input": x.numpy()})[0]
                diff = np.abs(ref - out)
                max_diff = max(max_diff, float(diff.max()))
                mean_diff += float(diff.sum())
                correct += int((out.argmax(1) == y.numpy()).sum())
                agree += int((out.argmax(1) == ref.argmax(1)).sum())
                total += y.size(0)
        rows.append({
            "model": name,
            "onnx_file": path.name,
            "opset": ONNX_OPSET,
            "onnx_size_mb": path.stat().st_size / (1024 ** 2),
            "max_abs_diff": max_diff,
            "mean_abs_diff": mean_diff / (total * 10),
            "within_1e-4": bool(max_diff <= ONNX_ATOL),
            "top1_agreement_pct": 100.0 * agree / total,
            "torch_accuracy": evaluate_cpu(model, test_loader),
            "ort_accuracy": 100.0 * correct / total,
            "torch_latency_ms": cpu_latency_ms(model),
            "ort_latency_ms": ort_latency_ms(sess),
            "onnxruntime": ort.__version__,
        })
    df = pd.DataFrame(rows)
    df["ort_speedup"] = df["torch_latency_ms"] / df["ort_latency_ms"]
    df.to_csv(RESULTS / "task4_onnx_validation.csv", index=False)
    return df


def plot_tradeoffs(df, path):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    colors = {"fp32": "#4C72B0", "quantized": "#C44E52", "onnx": "#8172B2"}
    for _, r in df.iterrows():
        c = colors.get(r["family"], "gray")
        for ax, xcol in ((axes[0], "latency_ms"), (axes[1], "size_mb")):
            ax.scatter(r[xcol], r["test_accuracy"], s=70, color=c, edgecolor="black", zorder=3)
            ax.annotate(r["variant"], (r[xcol], r["test_accuracy"]), textcoords="offset points",
                        xytext=(5, 4), fontsize=8)
    axes[0].set_xlabel(f"Batch-1 CPU latency, ms ({LATENCY_THREADS} thread, median)")
    axes[1].set_xlabel("On-disk size, MB (log)")
    axes[1].set_xscale("log")
    for ax, t in ((axes[0], "Accuracy vs latency"), (axes[1], "Accuracy vs size")):
        ax.set_ylabel("Test accuracy (%)")
        ax.set_title(t)
        ax.grid(alpha=0.3)
    handles = [plt.Line2D([], [], marker="o", ls="", color=v, markeredgecolor="black", label=k)
               for k, v in colors.items()]
    axes[0].legend(handles=handles, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def choose_deployments(df):
    best_acc = df["test_accuracy"].max()
    picks = []

    cloud = df.sort_values(["test_accuracy", "latency_ms"], ascending=[False, True]).iloc[0]
    picks.append(("Cloud", cloud, "highest accuracy; server CPU/GPU makes latency and size secondary"))

    edge_pool = df[df["test_accuracy"] >= best_acc - 1.0]
    edge = edge_pool.sort_values("latency_ms").iloc[0]
    picks.append(("Edge", edge, "lowest latency among variants within 1.0 pp of the best accuracy"))

    mobile_pool = df[(df["size_mb"] <= 1.0) & (df["family"] != "onnx")]
    if mobile_pool.empty:
        mobile_pool = df
    mobile = mobile_pool.sort_values(["test_accuracy", "latency_ms"], ascending=[False, True]).iloc[0]
    picks.append(("Mobile", mobile, "highest accuracy with size <= 1 MB (app bundle / RAM budget)"))

    tiny_pool = df[(df["family"] == "quantized") & (df["size_mb"] <= 0.25)]
    note = "INT8 and <= 256 KB (typical MCU flash budget); smallest such model"
    if tiny_pool.empty:
        tiny_pool = df[df["family"] == "quantized"]
        note = "no INT8 variant fits 256 KB, so the smallest INT8 model is chosen (needs a larger MCU)"
    tiny = tiny_pool.sort_values(["size_mb", "test_accuracy"], ascending=[True, False]).iloc[0]
    picks.append(("TinyML", tiny, note))

    return pd.DataFrame([{
        "target": t,
        "variant": r["variant"],
        "test_accuracy": r["test_accuracy"],
        "latency_ms": r["latency_ms"],
        "size_mb": r["size_mb"],
        "rule": why,
    } for t, r, why in picks])


def task6_project():
    metrics_path = PROJECT_RESULTS / "metrics.json"
    if not metrics_path.exists():
        sys.path.insert(0, str(PROJECT_SRC))
        import train_baseline
        train_baseline.main()
    with open(metrics_path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_report(ctx):
    b = ctx["backend_info"]
    m1, ex, acc1 = ctx["manual_df"], ctx["example_df"], ctx["weight_acc_df"]
    var, calib, onnx_df, deploy, proj = ctx["variants_df"], ctx["calib_df"], ctx["onnx_df"], ctx["deploy_df"], ctx["project"]
    v = var.set_index("variant")
    base = v.loc["baseline_fp32"]

    def r(name):
        return v.loc[name]

    def mse(bits, gran):
        return float(m1[(m1["bits"] == bits) & (m1["granularity"] == gran)]["mse"].iloc[0])

    fp32_acc = float(acc1[acc1["bits"] == 32]["test_accuracy"].iloc[0])

    def wacc(bits, gran):
        return float(acc1[(acc1["bits"] == bits) & (acc1["granularity"] == gran)]["test_accuracy"].iloc[0]) - fp32_acc

    dyn, sta = r("baseline_dynamic_int8"), r("baseline_static_int8")
    good_calib = calib[calib["calibration"] == "random_train_500"]["test_accuracy"].iloc[0]
    worst = calib.sort_values("test_accuracy").iloc[0]
    onnx_ok = bool(onnx_df["within_1e-4"].all())
    ob = onnx_df[onnx_df["model"] == "baseline_fp32"].iloc[0]
    ort_text = ("faster, thanks to graph-level fusion and lower per-call overhead"
                if ob["ort_speedup"] > 1.0 else
                "not faster here: for such a small graph eager PyTorch overhead is already low")

    show_var = var[["variant", "technique", "test_accuracy", "size_mb", "latency_ms",
                    "acc_delta_pp", "size_reduction_x", "speedup_x"]]
    show_onnx = onnx_df[["model", "opset", "max_abs_diff", "within_1e-4", "top1_agreement_pct",
                         "torch_accuracy", "ort_accuracy", "torch_latency_ms", "ort_latency_ms", "ort_speedup"]]
    show_m1 = m1[["bits", "granularity", "qmax", "scale", "mse", "max_abs_error", "sqnr_db", "levels_used", "zero_fraction"]]

    pc = proj.get("constraints", {})
    pick = dict(zip(deploy["target"], deploy["variant"]))
    lines = f"""# Lab 8: Quantization and Export

**Student:** Kyrylo
**Student ID:** 71608
**Dataset:** Fashion-MNIST
**Quantization backend:** `{b['backend']}` (machine `{b['machine']}`, processor `{b['processor']}`)
**PyTorch:** {b['torch']}
**Latency protocol:** batch size 1, CPU, {LATENCY_THREADS} thread, median of {LATENCY_RUNS} runs after {LATENCY_WARMUP} warm-up runs

## 1. Objective

This lab studies numerical-precision optimization (Reddi, Ch. 10, §10.5): manual symmetric quantization at 8/4/2 bits, post-training dynamic and static INT8 quantization, ONNX export with numerical verification, and the combination of quantization with the pruned and distilled models from Lab 7. The final goal is to select a deployment variant for Cloud, Edge, Mobile and TinyML targets using accuracy, latency, size and platform constraints together.

## 2. Models Used

All models come from Lab 7 so that the comparison is controlled (same data, normalization, split and test set).

| Model | Description | Source |
|---|---|---|
| baseline_fp32 | oversized 4-conv CNN, ~1.04M params | {ctx['sources']['baseline']} |
| pruned_fp32 | structured L2 filter pruning, ratio {STRUCTURED_RATIO} | {ctx['sources']['pruned']} |
| distilled_fp32 | <100k-param student trained with KD (T=4, alpha=0.5) | {ctx['sources']['distilled']} |

Structured pruning (not unstructured masking) is used as "the pruned model" because Lab 7 showed that only physically removed channels give real dense-kernel speedup; unstructured zeros would not change INT8 latency either.

## 3. Task 1 — Manual Quantization of One Weight Tensor

Tensor: `{MANUAL_TENSOR}` of the baseline, shape `{m1['shape'].iloc[0]}`. Symmetric quantization with zero-point 0:

- `scale = max(|W|) / qmax`, where `qmax = 2^(b-1) - 1` → 127 (int8), 7 (int4), 1 (int2)
- `q = clamp(round(W / scale), -qmax, qmax)`
- `Ŵ = q · scale`, error = `MSE(W, Ŵ)`

Per-tensor uses one `scale` for the whole tensor; per-channel uses one `scale` per output channel (axis 0).

Worked int8 example (first 8 weights, per-tensor `scale = {float(m1[(m1['bits']==8)&(m1['granularity']=='per-tensor')]['scale'].iloc[0]):.6g}`):

{md_table(ex, 6)}

Error analysis:

{md_table(show_m1, 4)}

![Manual quantization](results/task1_manual_quantization.png)

Observations:

1. Every bit removed roughly doubles the step size, so MSE grows by ~4× per bit (≈6 dB SQNR per bit). Per-tensor MSE went from **{mse(8,'per-tensor'):.3g}** (int8) to **{mse(4,'per-tensor'):.3g}** (int4) and **{mse(2,'per-tensor'):.3g}** (int2).
2. At 2 bits only the levels {{-1, 0, +1}}·scale exist, so most weights collapse to zero (see `zero_fraction`) — the tensor is effectively ternary.
3. Per-channel scaling gives lower error because the largest-magnitude channel no longer dictates the step size for every channel. Here max|W| differs by **{ctx['spread']:.1f}×** across output channels. Per-channel MSE vs per-tensor: int8 **{mse(8,'per-channel'):.3g}** vs **{mse(8,'per-tensor'):.3g}**, int4 **{mse(4,'per-channel'):.3g}** vs **{mse(4,'per-tensor'):.3g}**, int2 **{mse(2,'per-channel'):.3g}** vs **{mse(2,'per-tensor'):.3g}**.

Extension — applying the same weight-only quantization to **all** conv/linear layers of the baseline (activations kept in FP32):

{md_table(acc1, 3)}

Accuracy change vs FP32: INT8 per-tensor **{wacc(8,'per-tensor'):+.2f} pp**, INT4 per-tensor **{wacc(4,'per-tensor'):+.2f} pp** vs per-channel **{wacc(4,'per-channel'):+.2f} pp**, INT2 per-channel **{wacc(2,'per-channel'):+.2f} pp**. INT8 weights are effectively free, INT4 depends on the scale granularity, and at INT2 post-training rounding alone is not enough — this is the regime where quantization-aware training (§10.5.5.2) is needed, because the network has to learn weights that survive the coarse grid.

## 4. Task 2 — Post-Training Dynamic Quantization

Backend: **`{b['backend']}`** (`fbgemm` is selected on Intel/AMD x86, `qnnpack` on Apple Silicon/ARM; supported engines on this machine: {b['supported_engines']}).

`torch.ao.quantization.quantize_dynamic(model, {{nn.Linear}}, dtype=torch.qint8)` stores Linear weights in INT8 and quantizes activations on the fly at run time. Convolutions are not covered by dynamic quantization in PyTorch and stay FP32.

| Variant | Accuracy (%) | Size (MB) | Latency (ms) |
|---|---:|---:|---:|
| baseline_fp32 | {base['test_accuracy']:.2f} | {base['size_mb']:.3f} | {base['latency_ms']:.3f} |
| baseline_dynamic_int8 | {dyn['test_accuracy']:.2f} | {dyn['size_mb']:.3f} | {dyn['latency_ms']:.3f} |

Size shrinks by **{base['size_mb']/dyn['size_mb']:.2f}×** because `fc1` (6272×128 ≈ 0.80M weights) holds most of the parameters. Latency changes by **{base['latency_ms']/dyn['latency_ms']:.2f}×** only: the run time is dominated by the FP32 convolutions (≈58.8M MACs), which dynamic quantization does not touch. Accuracy change: **{dyn['test_accuracy']-base['test_accuracy']:+.2f} pp**.

## 5. Task 3 — Post-Training Static Quantization

FX graph mode is used: `prepare_fx` fuses Conv+ReLU / Linear+ReLU and inserts observers (`get_default_qconfig_mapping('{b['backend']}')`: per-channel symmetric INT8 weights, per-tensor affine UINT8 activations with histogram observers), the model is calibrated on **{CALIB_SIZE} random training images** (fixed seed, drawn from the 55k training split, never from validation/test), then `convert_fx` produces a fully INT8 graph.

| Variant | Accuracy (%) | Size (MB) | Latency (ms) |
|---|---:|---:|---:|
| baseline_fp32 | {base['test_accuracy']:.2f} | {base['size_mb']:.3f} | {base['latency_ms']:.3f} |
| baseline_static_int8 | {sta['test_accuracy']:.2f} | {sta['size_mb']:.3f} | {sta['latency_ms']:.3f} |

Static quantization reduces size by **{base['size_mb']/sta['size_mb']:.2f}×**, latency by **{base['latency_ms']/sta['latency_ms']:.2f}×**, and changes accuracy by **{sta['test_accuracy']-base['test_accuracy']:+.2f} pp**. Unlike dynamic quantization, the convolutions themselves now run in INT8 kernels.

### Why the calibration subset must represent real data

Static quantization fixes the activation `scale` and `zero_point` of every layer **once**, from the ranges the observers see during calibration. At inference time nothing adapts. If the calibration data does not look like deployment data:

- ranges that are **too narrow** (e.g. one class, too few images) make real activations saturate at the clipping limit → large clipping error;
- ranges that are **too wide** (e.g. noise or outliers) waste most of the 256 levels on values that never occur → large rounding error for the real values;
- class-biased calibration tunes the ranges to features of one class and hurts the others.

Calibration ablation (same baseline, same quantization recipe, only the calibration data changes):

{md_table(calib, 3)}

The representative set gives **{good_calib:.2f}%**; the worst setting (`{worst['calibration']}`) gives **{worst['test_accuracy']:.2f}%**. 500 random training images are enough because they cover all classes in their natural proportions; the exact number matters much less than representativeness.

## 6. Task 4 — ONNX Export and ONNX Runtime

Exported with `torch.onnx.export` (opset {ONNX_OPSET}, dynamic batch axis, constant folding), validated with `onnx.checker`, and executed with ONNX Runtime `CPUExecutionProvider` ({LATENCY_THREADS} intra-op thread, full graph optimizations). Outputs were compared with PyTorch logits on the **entire 10,000-image test set**.

{md_table(show_onnx, 4)}

Numerical agreement: maximum absolute logit difference for the baseline is **{ob['max_abs_diff']:.2e}** — {'**within** the 1e-4 tolerance for every exported model' if onnx_ok else '**NOT** within 1e-4 for at least one model (see table)'}; top-1 predictions agree on {ob['top1_agreement_pct']:.2f}% of test images. ONNX Runtime batch-1 latency for the baseline is **{ob['ort_latency_ms']:.3f} ms** vs **{ob['torch_latency_ms']:.3f} ms** in eager PyTorch (**{ob['ort_speedup']:.2f}×**) — ONNX Runtime is {ort_text}.

## 7. Task 5 — Combined Variants and Deployment Choice

Pruned+quant and distilled+quant use the same static INT8 recipe and the same 500-image calibration set.

{md_table(show_var, 3)}

`acc_delta_pp`, `size_reduction_x` and `speedup_x` are relative to `baseline_fp32`.

![Accuracy vs latency and size](results/task5_accuracy_latency_size.png)

### Deployment decision

{md_table(deploy, 3)}

- **Cloud → `{pick['Cloud']}`** — accuracy is the main objective; compute and memory are cheap and requests can be batched. Serving it through ONNX Runtime (Task 4) keeps the accuracy and lowers per-request overhead.
- **Edge → `{pick['Edge']}`** (x86/ARM gateway, Jetson/RPi-class CPU) — latency matters but a ~1 pp accuracy budget is acceptable, so the fastest variant inside that budget is chosen.
- **Mobile → `{pick['Mobile']}`** — app size, RAM and battery dominate, so the model must stay below 1 MB; among such models the most accurate one is chosen. Deployment path: ONNX Runtime Mobile / ExecuTorch with the `qnnpack`/XNNPACK INT8 kernels.
- **TinyML → `{pick['TinyML']}`** (Cortex-M class, ~256 KB flash, often no FPU) — only an integer-only model of a few hundred KB or less is feasible, so the smallest INT8 model is chosen; it would be converted further (e.g. TFLite Micro / CMSIS-NN) reusing the same INT8 calibration.

## 8. Task 6 — Individual Project Milestone

The project (Fashion-MNIST compact clothing classifier, Lab 6 proposal) is committed under `lab08/project/`:

- `project/config.yaml` — YAML configuration (seed, split, training, deployment constraints)
- `project/src/data_pipeline.py` — Lab 4-style pipeline: ingest → validate (shape, dtype, labels, class balance, duplicates) → deterministic split → normalization fitted on train only → loaders + manifest with SHA-256 hashes
- `project/src/train_baseline.py` — trains the Lab 3 CNN baseline and writes metrics
- `project/results/baseline.pt` — trained baseline model
- `project/results/metrics.json`, `project/results/history.csv`, `project/results/data_manifest.json`

| Metric | Value |
|---|---:|
| Test accuracy (%) | {proj.get('test_accuracy', float('nan')):.2f} |
| Test macro-F1 | {proj.get('test_macro_f1', float('nan')):.4f} |
| Parameters | {proj.get('params', 0):,} |
| Size (MB) | {proj.get('size_mb', float('nan')):.4f} |
| Batch-1 latency (ms) | {proj.get('latency_ms_batch1_cpu_1thread', float('nan')):.3f} |
| Latency ≤ {pc.get('max_latency_ms', 50):g} ms | {pc.get('latency_ok')} |
| Size ≤ {pc.get('max_size_mb', 5):g} MB | {pc.get('size_ok')} |
| Lab 3 reference accuracy (%) | {proj.get('reference_lab3_test_accuracy', float('nan')):.2f} |

## 9. Main Conclusions

1. Symmetric INT8 quantization of weights is essentially lossless; error grows ~4× per removed bit, and per-channel scales are mandatory below 8 bits.
2. Dynamic quantization is a one-line change that mainly compresses Linear-heavy models; it does not accelerate convolution-dominated CNNs.
3. Static quantization quantizes convolutions too and gives real speedup, but only with a calibration set that represents deployment data.
4. ONNX export is numerically faithful (≤1e-4) and ONNX Runtime reduces per-call overhead, making it the natural serving format.
5. Compression techniques compose: structured pruning or distillation followed by INT8 quantization gives the smallest and fastest models, and the right variant depends on the target platform rather than on one metric.

## 10. Graded Evidence

- `results/task1_manual_quantization.csv`, `results/task1_int8_worked_example.csv`, `results/task1_weight_only_model_accuracy.csv`, `results/task1_manual_quantization.png` — manual quantization error analysis
- `results/task2_task3_quantization.csv`, `results/task3_calibration_ablation.csv` — dynamic/static PTQ and calibration study
- `results/task4_onnx_validation.csv` — ONNX validation (tolerance, accuracy, latency)
- `results/task5_variant_comparison.csv`, `results/task5_accuracy_latency_size.png`, `results/task5_deployment_choice.csv` — variant comparison
- `results/environment.json` — backend and hardware record
- `project/` — project baseline committed (pipeline, model, `metrics.json`)
"""
    REPORT_PATH.write_text(lines, encoding="utf-8")


def main():
    seed_everything()
    device = L7.get_device()
    backend, backend_info = select_backend()
    print(f"Quantization backend: {backend} | machine: {backend_info['machine']} | device for training: {device}")
    with open(RESULTS / "environment.json", "w", encoding="utf-8") as f:
        json.dump(backend_info, f, indent=2)

    train_set, train_loader, val_loader, test_loader = build_loaders()

    baseline, src_b = get_baseline(train_loader, val_loader, device)
    pruned, src_p = get_structured(baseline, train_loader, val_loader, device)
    student, src_s = get_student(baseline, train_loader, val_loader, device)
    sources = {"baseline": src_b, "pruned": src_p, "distilled": src_s}
    print(sources)

    print("Task 1: manual quantization")
    manual_df, example_df, weight_acc_df, spread = task1_manual(baseline, test_loader)

    print("Task 2/3: dynamic and static PTQ")
    calib_loaders, calib_idx = calibration_sets(train_set)
    pd.DataFrame({"train_subset_index": calib_idx}).to_csv(RESULTS / "task3_calibration_indices.csv", index=False)
    rep_loader = calib_loaders["random_train_500"][0]

    rows = [
        measure_variant("baseline_fp32", baseline, test_loader, "fp32", "none (Lab 7 teacher)", src_b),
        measure_variant("pruned_fp32", pruned, test_loader, "fp32", f"structured pruning r={STRUCTURED_RATIO}", src_p),
        measure_variant("distilled_fp32", student, test_loader, "fp32", "knowledge distillation", src_s),
        measure_variant("baseline_dynamic_int8", dynamic_quantize(baseline), test_loader, "quantized",
                        f"dynamic PTQ (Linear, {backend})"),
        measure_variant("baseline_static_int8", static_quantize(baseline, rep_loader, backend), test_loader,
                        "quantized", f"static PTQ ({backend}, {CALIB_SIZE} calib)"),
        measure_variant("pruned_static_int8", static_quantize(pruned, rep_loader, backend), test_loader,
                        "quantized", "pruned + static PTQ"),
        measure_variant("distilled_static_int8", static_quantize(student, rep_loader, backend), test_loader,
                        "quantized", "distilled + static PTQ"),
    ]
    quant_df = pd.DataFrame(rows)
    quant_df[quant_df["variant"].isin(["baseline_fp32", "baseline_dynamic_int8", "baseline_static_int8"])] \
        .to_csv(RESULTS / "task2_task3_quantization.csv", index=False)

    calib_rows = []
    for key, (loader, desc) in calib_loaders.items():
        qm = static_quantize(baseline, loader, backend)
        calib_rows.append({"calibration": key, "description": desc,
                           "test_accuracy": evaluate_cpu(qm, test_loader)})
    calib_df = pd.DataFrame(calib_rows)
    calib_df["delta_vs_fp32_pp"] = calib_df["test_accuracy"] - rows[0]["test_accuracy"]
    calib_df.to_csv(RESULTS / "task3_calibration_ablation.csv", index=False)

    print("Task 4: ONNX export")
    onnx_df = task4_onnx({"baseline_fp32": baseline, "distilled_fp32": student}, test_loader)
    ob = onnx_df[onnx_df["model"] == "baseline_fp32"].iloc[0]
    rows.append({
        "variant": "baseline_fp32_onnxruntime",
        "family": "onnx",
        "technique": f"ONNX opset {ONNX_OPSET} + ORT",
        "test_accuracy": ob["ort_accuracy"],
        "size_mb": ob["onnx_size_mb"],
        "latency_ms": ob["ort_latency_ms"],
        "params": rows[0]["params"],
        "source": "exported from baseline_fp32",
    })

    print("Task 5: comparison")
    variants_df = pd.DataFrame(rows)
    b = variants_df.iloc[0]
    variants_df["acc_delta_pp"] = variants_df["test_accuracy"] - b["test_accuracy"]
    variants_df["size_reduction_x"] = b["size_mb"] / variants_df["size_mb"]
    variants_df["speedup_x"] = b["latency_ms"] / variants_df["latency_ms"]
    variants_df.to_csv(RESULTS / "task5_variant_comparison.csv", index=False)
    plot_tradeoffs(variants_df, RESULTS / "task5_accuracy_latency_size.png")
    deploy_df = choose_deployments(variants_df)
    deploy_df.to_csv(RESULTS / "task5_deployment_choice.csv", index=False)

    print("Task 6: project baseline")
    project = task6_project()

    write_report({
        "backend_info": backend_info, "sources": sources,
        "manual_df": manual_df, "example_df": example_df, "weight_acc_df": weight_acc_df, "spread": spread,
        "variants_df": variants_df, "calib_df": calib_df, "onnx_df": onnx_df,
        "deploy_df": deploy_df, "project": project,
    })
    print(variants_df.to_string(index=False))
    print(f"Report: {REPORT_PATH}")
    print(f"Results: {RESULTS}")


if __name__ == "__main__":
    main()
