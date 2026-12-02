# Lab 8: Quantization and Export

**Student:** Kyrylo
**Student ID:** 71608
**Dataset:** Fashion-MNIST
**Quantization backend:** `fbgemm` (machine `AMD64`, processor `AMD64 Family 25 Model 80 Stepping 0, AuthenticAMD`)
**PyTorch:** 2.3.1+cpu
**Latency protocol:** batch size 1, CPU, 1 thread, median of 300 runs after 50 warm-up runs

## 1. Objective

This lab studies numerical-precision optimization (Reddi, Ch. 10, §10.5): manual symmetric quantization at 8/4/2 bits, post-training dynamic and static INT8 quantization, ONNX export with numerical verification, and the combination of quantization with the pruned and distilled models from Lab 7. The final goal is to select a deployment variant for Cloud, Edge, Mobile and TinyML targets using accuracy, latency, size and platform constraints together.

## 2. Models Used

All models come from Lab 7 so that the comparison is controlled (same data, normalization, split and test set).

| Model | Description | Source |
|---|---|---|
| baseline_fp32 | oversized 4-conv CNN, ~1.04M params | loaded `lab07/results/task1_baseline.pt` |
| pruned_fp32 | structured L2 filter pruning, ratio 0.25 | loaded `lab07/results/task2_structured_0_25.pt` |
| distilled_fp32 | <100k-param student trained with KD (T=4, alpha=0.5) | loaded `lab07/results/task4_student_distilled.pt` |

Structured pruning (not unstructured masking) is used as "the pruned model" because Lab 7 showed that only physically removed channels give real dense-kernel speedup; unstructured zeros would not change INT8 latency either.

## 3. Task 1 — Manual Quantization of One Weight Tensor

Tensor: `conv3.weight` of the baseline, shape `128x64x3x3`. Symmetric quantization with zero-point 0:

- `scale = max(|W|) / qmax`, where `qmax = 2^(b-1) - 1` → 127 (int8), 7 (int4), 1 (int2)
- `q = clamp(round(W / scale), -qmax, qmax)`
- `Ŵ = q · scale`, error = `MSE(W, Ŵ)`

Per-tensor uses one `scale` for the whole tensor; per-channel uses one `scale` per output channel (axis 0).

Worked int8 example (first 8 weights, per-tensor `scale = 0.00176127`):

| w_fp32 | w_div_scale | q_int8 | w_dequant | abs_error |
|---:|---:|---:|---:|---:|
| 0.031452 | 17.857555 | 18 | 0.031703 | 0.000250883 |
| 0.029902 | 16.977480 | 17 | 0.029942 | 3.96632e-05 |
| -0.013646 | -7.748003 | -8 | -0.014090 | 0.000443833 |
| -0.017774 | -10.091513 | -10 | -0.017613 | 0.000161178 |
| -0.010008 | -5.682423 | -6 | -0.010568 | 0.000559338 |
| 0.002722 | 1.545742 | 2 | 0.003523 | 0.00080007 |
| -0.000377431 | -0.214295 | 0 | 0.000000 | 0.000377431 |
| -0.007935 | -4.505385 | -5 | -0.008806 | 0.000871148 |

Error analysis:

| bits | granularity | qmax | scale | mse | max_abs_error | sqnr_db | levels_used | zero_fraction |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 8 | per-tensor | 127 | 0.0018 | 2.478e-07 | 0.0008806 | 35.7380 | 185 | 0.0697 |
| 8 | per-channel | 127 | 0.0008149 | 6.376e-08 | 0.0008803 | 41.6334 | 255 | 0.0509 |
| 4 | per-tensor | 7 | 0.0320 | 7.9e-05 | 0.0160 | 10.7027 | 15 | 0.4201 |
| 4 | per-channel | 7 | 0.0148 | 2.088e-05 | 0.0160 | 16.4821 | 15 | 0.2188 |
| 2 | per-tensor | 1 | 0.2237 | 0.0009101 | 0.1118 | 0.0882 | 3 | 0.9980 |
| 2 | per-channel | 1 | 0.1035 | 0.0007117 | 0.1060 | 1.1562 | 3 | 0.9100 |

![Manual quantization](results/task1_manual_quantization.png)

Observations:

1. Every bit removed roughly doubles the step size, so MSE grows by ~4× per bit (≈6 dB SQNR per bit). Per-tensor MSE went from **2.48e-07** (int8) to **7.9e-05** (int4) and **0.00091** (int2).
2. At 2 bits only the levels {-1, 0, +1}·scale exist, so most weights collapse to zero (see `zero_fraction`) — the tensor is effectively ternary.
3. Per-channel scaling gives lower error because the largest-magnitude channel no longer dictates the step size for every channel. Here max|W| differs by **1259746560.0×** across output channels. Per-channel MSE vs per-tensor: int8 **6.38e-08** vs **2.48e-07**, int4 **2.09e-05** vs **7.9e-05**, int2 **0.000712** vs **0.00091**.

Extension — applying the same weight-only quantization to **all** conv/linear layers of the baseline (activations kept in FP32):

| bits | granularity | test_accuracy |
|---:|---|---:|
| 32 | fp32 | 91.510 |
| 8 | per-tensor | 91.480 |
| 8 | per-channel | 91.500 |
| 4 | per-tensor | 91.480 |
| 4 | per-channel | 91.040 |
| 2 | per-tensor | 10.000 |
| 2 | per-channel | 50.580 |

Accuracy change vs FP32: INT8 per-tensor **-0.03 pp**, INT4 per-tensor **-0.03 pp** vs per-channel **-0.47 pp**, INT2 per-channel **-40.93 pp**. INT8 weights are effectively free, INT4 depends on the scale granularity, and at INT2 post-training rounding alone is not enough — this is the regime where quantization-aware training (§10.5.5.2) is needed, because the network has to learn weights that survive the coarse grid.

## 4. Task 2 — Post-Training Dynamic Quantization

Backend: **`fbgemm`** (`fbgemm` is selected on Intel/AMD x86, `qnnpack` on Apple Silicon/ARM; supported engines on this machine: none, onednn, x86, fbgemm).

`torch.ao.quantization.quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8)` stores Linear weights in INT8 and quantizes activations on the fly at run time. Convolutions are not covered by dynamic quantization in PyTorch and stay FP32.

| Variant | Accuracy (%) | Size (MB) | Latency (ms) |
|---|---:|---:|---:|
| baseline_fp32 | 91.51 | 3.989 | 2.195 |
| baseline_dynamic_int8 | 91.56 | 1.690 | 2.272 |

Size shrinks by **2.36×** because `fc1` (6272×128 ≈ 0.80M weights) holds most of the parameters. Latency changes by **0.97×** only: the run time is dominated by the FP32 convolutions (≈58.8M MACs), which dynamic quantization does not touch. Accuracy change: **+0.05 pp**.

## 5. Task 3 — Post-Training Static Quantization

FX graph mode is used: `prepare_fx` fuses Conv+ReLU / Linear+ReLU and inserts observers (`get_default_qconfig_mapping('fbgemm')`: per-channel symmetric INT8 weights, per-tensor affine UINT8 activations with histogram observers), the model is calibrated on **500 random training images** (fixed seed, drawn from the 55k training split, never from validation/test), then `convert_fx` produces a fully INT8 graph.

| Variant | Accuracy (%) | Size (MB) | Latency (ms) |
|---|---:|---:|---:|
| baseline_fp32 | 91.51 | 3.989 | 2.195 |
| baseline_static_int8 | 91.49 | 1.016 | 1.012 |

Static quantization reduces size by **3.92×**, latency by **2.17×**, and changes accuracy by **-0.02 pp**. Unlike dynamic quantization, the convolutions themselves now run in INT8 kernels.

### Why the calibration subset must represent real data

Static quantization fixes the activation `scale` and `zero_point` of every layer **once**, from the ranges the observers see during calibration. At inference time nothing adapts. If the calibration data does not look like deployment data:

- ranges that are **too narrow** (e.g. one class, too few images) make real activations saturate at the clipping limit → large clipping error;
- ranges that are **too wide** (e.g. noise or outliers) waste most of the 256 levels on values that never occur → large rounding error for the real values;
- class-biased calibration tunes the ranges to features of one class and hurts the others.

Calibration ablation (same baseline, same quantization recipe, only the calibration data changes):

| calibration | description | test_accuracy | delta_vs_fp32_pp |
|---|---|---:|---:|
| random_train_500 | 500 random training images (required setting) | 91.490 | -0.020 |
| single_class_500 | 500 training images of one class (Trouser) | 91.510 | 0.000 |
| gaussian_noise_500 | 500 synthetic N(0, 3^2) noise images | 91.190 | -0.320 |
| random_train_10 | only 10 random training images | 91.490 | -0.020 |

The representative set gives **91.49%**; the worst setting (`gaussian_noise_500`) gives **91.19%**. 500 random training images are enough because they cover all classes in their natural proportions; the exact number matters much less than representativeness.

## 6. Task 4 — ONNX Export and ONNX Runtime

Exported with `torch.onnx.export` (opset 17, dynamic batch axis, constant folding), validated with `onnx.checker`, and executed with ONNX Runtime `CPUExecutionProvider` (1 intra-op thread, full graph optimizations). Outputs were compared with PyTorch logits on the **entire 10,000-image test set**.

| model | opset | max_abs_diff | within_1e-4 | top1_agreement_pct | torch_accuracy | ort_accuracy | torch_latency_ms | ort_latency_ms | ort_speedup |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| baseline_fp32 | 17 | 7.629e-06 | True | 100.0000 | 91.5100 | 91.5100 | 2.2650 | 1.0101 | 2.2424 |
| distilled_fp32 | 17 | 1.431e-05 | True | 100.0000 | 87.7200 | 87.7200 | 0.5275 | 0.0683 | 7.7233 |

Numerical agreement: maximum absolute logit difference for the baseline is **7.63e-06** — **within** the 1e-4 tolerance for every exported model; top-1 predictions agree on 100.00% of test images. ONNX Runtime batch-1 latency for the baseline is **1.010 ms** vs **2.265 ms** in eager PyTorch (**2.24×**) — ONNX Runtime is faster, thanks to graph-level fusion and lower per-call overhead.

## 7. Task 5 — Combined Variants and Deployment Choice

Pruned+quant and distilled+quant use the same static INT8 recipe and the same 500-image calibration set.

| variant | technique | test_accuracy | size_mb | latency_ms | acc_delta_pp | size_reduction_x | speedup_x |
|---|---|---:|---:|---:|---:|---:|---:|
| baseline_fp32 | none (Lab 7 teacher) | 91.510 | 3.989 | 2.195 | 0.000 | 1.000 | 1.000 |
| pruned_fp32 | structured pruning r=0.25 | 92.070 | 2.822 | 1.664 | 0.560 | 1.413 | 1.319 |
| distilled_fp32 | knowledge distillation | 87.720 | 0.333 | 0.380 | -3.790 | 11.994 | 5.781 |
| baseline_dynamic_int8 | dynamic PTQ (Linear, fbgemm) | 91.560 | 1.690 | 2.272 | 0.050 | 2.361 | 0.966 |
| baseline_static_int8 | static PTQ (fbgemm, 500 calib) | 91.490 | 1.016 | 1.012 | -0.020 | 3.925 | 2.169 |
| pruned_static_int8 | pruned + static PTQ | 92.060 | 0.723 | 0.772 | 0.550 | 5.517 | 2.843 |
| distilled_static_int8 | distilled + static PTQ | 87.610 | 0.094 | 0.409 | -3.900 | 42.277 | 5.363 |
| baseline_fp32_onnxruntime | ONNX opset 17 + ORT | 91.510 | 3.986 | 1.010 | 0.000 | 1.001 | 2.173 |

`acc_delta_pp`, `size_reduction_x` and `speedup_x` are relative to `baseline_fp32`.

![Accuracy vs latency and size](results/task5_accuracy_latency_size.png)

### Deployment decision

| target | variant | test_accuracy | latency_ms | size_mb | rule |
|---|---|---:|---:|---:|---|
| Cloud | pruned_fp32 | 92.070 | 1.664 | 2.822 | highest accuracy; server CPU/GPU makes latency and size secondary |
| Edge | pruned_static_int8 | 92.060 | 0.772 | 0.723 | lowest latency among variants within 1.0 pp of the best accuracy |
| Mobile | pruned_static_int8 | 92.060 | 0.772 | 0.723 | highest accuracy with size <= 1 MB (app bundle / RAM budget) |
| TinyML | distilled_static_int8 | 87.610 | 0.409 | 0.094 | INT8 and <= 256 KB (typical MCU flash budget); smallest such model |

- **Cloud → `pruned_fp32`** — accuracy is the main objective; compute and memory are cheap and requests can be batched. Serving it through ONNX Runtime (Task 4) keeps the accuracy and lowers per-request overhead.
- **Edge → `pruned_static_int8`** (x86/ARM gateway, Jetson/RPi-class CPU) — latency matters but a ~1 pp accuracy budget is acceptable, so the fastest variant inside that budget is chosen.
- **Mobile → `pruned_static_int8`** — app size, RAM and battery dominate, so the model must stay below 1 MB; among such models the most accurate one is chosen. Deployment path: ONNX Runtime Mobile / ExecuTorch with the `qnnpack`/XNNPACK INT8 kernels.
- **TinyML → `distilled_static_int8`** (Cortex-M class, ~256 KB flash, often no FPU) — only an integer-only model of a few hundred KB or less is feasible, so the smallest INT8 model is chosen; it would be converted further (e.g. TFLite Micro / CMSIS-NN) reusing the same INT8 calibration.

## 8. Task 6 — Individual Project Milestone

The project (Fashion-MNIST compact clothing classifier, Lab 6 proposal) is committed under `lab08/project/`:

- `project/config.yaml` — YAML configuration (seed, split, training, deployment constraints)
- `project/src/data_pipeline.py` — Lab 4-style pipeline: ingest → validate (shape, dtype, labels, class balance, duplicates) → deterministic split → normalization fitted on train only → loaders + manifest with SHA-256 hashes
- `project/src/train_baseline.py` — trains the Lab 3 CNN baseline and writes metrics
- `project/results/baseline.pt` — trained baseline model
- `project/results/metrics.json`, `project/results/history.csv`, `project/results/data_manifest.json`

| Metric | Value |
|---|---:|
| Test accuracy (%) | 89.49 |
| Test macro-F1 | 0.8954 |
| Parameters | 20,490 |
| Size (MB) | 0.0808 |
| Batch-1 latency (ms) | 0.416 |
| Latency ≤ 50 ms | True |
| Size ≤ 5 MB | True |
| Lab 3 reference accuracy (%) | 89.11 |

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
