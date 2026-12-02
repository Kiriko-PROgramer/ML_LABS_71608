# Lab 9: Benchmarking and Acceleration Concepts

**Student:** Kyrylo
**Student ID:** 71608
**Workload:** single-sample inference of the project Fashion-MNIST CNN (`lab08/project/results/baseline.pt`)
**CPU:** AMD Ryzen 9 5900HX with Radeon Graphics — 8 physical / 16 logical cores, max clock 3301 MHz, RAM 15.4 GB
**Software:** Python 3.11.9, PyTorch 2.3.1+cpu, ONNX Runtime 1.18.0, CodeCarbon 2.4.2
**Run date (UTC):** 2026-12-02T14:02:49+00:00

## 1. Task 1 — Benchmark Protocol

The protocol was written **before** measuring and is committed as [`protocol.md`](protocol.md). Summary:

| Item | Value |
|---|---|
| Workload | batch-1 inference, project CNN (Conv16-Conv32-FC10), real test images |
| Metrics | latency p50 / p95 / p99, throughput (samples/s), speedup, FLOP/s, GB/s, kWh, kg CO₂eq |
| Warm-up | 10 calls (discarded, logged separately) |
| Repetitions | 100 timed calls per configuration |
| Trials | 5 independent trials per configuration (run-to-run variation) |
| Seed | 42 |
| Threads | 8 (= physical cores) except in Task 4 |
| Timer | `time.perf_counter_ns()`, one forward call per sample |

Controlled-conditions checklist (Ch. 12.4), recorded at run time:

| Check | Required | Recorded |
|---|---|---|
| Laptop plugged in | yes | yes |
| Battery level | — | 100.0 % |
| Power plan | recorded, unchanged during the run | Balanced |
| Other apps closed | CPU idle before start | CPU load over 2 s before start: **1.6%** |
| Dataset local | no network during timing | yes (downloaded in Lab 8) |
| Fixed seed | 42 | 42 |

Full environment: `results/environment.json`.

## 2. Task 2 — Single-Sample Latency

5 trials × 100 calls = **500 measured calls** on a freshly loaded model.

| p50 (ms) | p95 (ms) | p99 (ms) | mean (ms) | std (ms) | min (ms) | max (ms) |
|---:|---:|---:|---:|---:|---:|---:|
| 0.1993 | 0.2075 | 0.2187 | 0.1981 | 0.0082 | 0.1701 | 0.2492 |

Per-trial percentiles:

| trial | p50_ms | p95_ms | p99_ms | mean_ms |
|---:|---:|---:|---:|---:|
| 1 | 0.1895 | 0.1977 | 0.2001 | 0.1877 |
| 2 | 0.2017 | 0.2059 | 0.2177 | 0.2023 |
| 3 | 0.1981 | 0.2096 | 0.2144 | 0.1994 |
| 4 | 0.2010 | 0.2083 | 0.2165 | 0.2011 |
| 5 | 0.1986 | 0.2072 | 0.2373 | 0.1998 |

![Latency histogram and cold start](results/task2_latency_histogram.png)

The distribution is right-skewed: most calls cluster around p50, while OS scheduling, interrupts and cache misses produce a long tail (p99 / p50 = **1.10×**). This is why the mean alone is a poor summary and p95/p99 are reported.

### Cold-start effects

Within the process, the very first forward call of the fresh model took **3.021 ms**, i.e. **15.2×** the steady-state p50. Median of each warm-up position across trials:

| warmup_iter | median_latency_over_trials_ms |
|---:|---:|
| 1 | 0.2359 |
| 2 | 0.2071 |
| 3 | 0.2039 |
| 4 | 0.1997 |
| 5 | 0.2006 |
| 6 | 0.1993 |
| 7 | 0.2017 |
| 8 | 0.1996 |
| 9 | 0.1998 |
| 10 | 0.1976 |

A separate fresh Python process was started 3 times to measure the full cold start (median values):

| import torch (ms) | load model (ms) | 1st inference (ms) | 2nd inference (ms) | warm inference (ms) |
|---:|---:|---:|---:|---:|
| 1484.8 | 18.8 | 2.500 | 0.261 | 0.174 |

The first inference is slow because PyTorch lazily initializes the thread pool, selects/creates oneDNN convolution primitives and allocates memory, and because code and weights are not yet in the CPU caches. After one or two calls latency drops to the steady state, so the 10 warm-up calls in the protocol are sufficient. For a serving system the real cold start is dominated by `import torch` and model loading, not by the inference itself.

## 3. Task 3 — Throughput vs Batch Size

| batch_size | median_batch_latency_ms | per_sample_latency_ms | throughput_sps | throughput_std | gain_vs_prev |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.183 | 0.183 | 5473.454 | 274.846 | nan |
| 2 | 0.442 | 0.221 | 4528.986 | 343.972 | 0.827 |
| 4 | 0.563 | 0.141 | 7108.584 | 674.537 | 1.570 |
| 8 | 0.708 | 0.088 | 11306.621 | 770.414 | 1.591 |
| 16 | 0.939 | 0.059 | 17032.148 | 498.031 | 1.506 |
| 32 | 1.590 | 0.050 | 20130.217 | 1010.739 | 1.182 |
| 64 | 2.756 | 0.043 | 23222.482 | 1160.657 | 1.154 |
| 128 | 5.820 | 0.045 | 21992.182 | 229.136 | 0.947 |

![Throughput vs batch size](results/task3_throughput_batch.png)

Throughput rises from **5,473** samples/s at batch 1 to a maximum of **23,222** samples/s at batch **64** (**4.2×**). Using the rule "next doubling gives < 5 % more throughput", throughput **stops improving after batch 1**. Small batches are dominated by fixed per-call overhead (Python dispatch, operator launch), which batching amortizes; once the per-call overhead is negligible the CPU's compute and memory resources are saturated, and larger batches only increase latency per request.

## 4. Task 4 — CPU Thread Scaling

| batch_size | threads | median_latency_ms | speedup | ideal_speedup | parallel_efficiency |
|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0.249 | 1.000 | 1.000 | 1.000 |
| 1 | 2 | 0.187 | 1.331 | 2.000 | 0.666 |
| 1 | 4 | 0.167 | 1.492 | 4.000 | 0.373 |
| 1 | 8 | 0.207 | 1.204 | 8.000 | 0.150 |
| 1 | 16 | 0.256 | 0.972 | 16.000 | 0.061 |
| 64 | 1 | 10.981 | 1.000 | 1.000 | 1.000 |
| 64 | 2 | 5.786 | 1.898 | 2.000 | 0.949 |
| 64 | 4 | 4.185 | 2.624 | 4.000 | 0.656 |
| 64 | 8 | 2.794 | 3.930 | 8.000 | 0.491 |
| 64 | 16 | 2.639 | 4.161 | 16.000 | 0.260 |

![Thread scaling](results/task4_thread_scaling.png)

- Batch 1: best speedup **1.49×** at **4** threads (efficiency 37%).
- Batch 64: best speedup **4.16×** at **16** threads (efficiency 26%).

Scaling is far from the ideal linear line. At batch 1 the model has only ~2 MFLOP of work per call, so splitting it over threads mostly adds synchronization overhead (Amdahl's law: the serial Python/dispatch part does not parallelize). At larger batch there is more parallel work and scaling is better, but it flattens near the number of physical cores (8); hyper-threads share the same execution units and memory bandwidth, so going beyond physical cores gives little or negative gain.

## 5. Task 5 — Roofline-Style Experiment

Peak values used for the roof:

| Quantity | Value | Source |
|---|---:|---|
| Peak FP32 compute | 1178 GFLOP/s | AMD Ryzen 9 5900HX (Zen 3): 8 cores x 4.6 GHz max boost x 32 FP32 FLOP/cycle (2x256-bit FMA) = 1177.6 GFLOP/s (844.8 at 3.3 GHz base); memory DDR4-3200 dual channel = 2 x 8 B x 3200 MT/s = 51.2 GB/s (AMD product page) |
| Peak memory bandwidth | 51.2 GB/s | same |
| Ridge point | 23.0 FLOP/byte | peak compute / peak bandwidth |

Formulas: matmul FLOP/s = `2·n³ / time`, arithmetic intensity = `2n³ / (3·4·n²) = n/6`; element-wise add bandwidth = `3·4·N / time`, arithmetic intensity = `N / 12N = 1/12` FLOP/byte. The CNN points use FLOPs and bytes counted per layer with forward hooks.

| kernel | time_ms | achieved_gflops | achieved_gbs | arith_intensity | pct_of_roof | roofline_class | observed_limiter |
|---|---:|---:|---:|---:|---:|---|---|
| matmul n=128 | 0.023 | 183.558 | 8.604 | 21.333 | 16.805 | memory-bound | overhead/latency-bound (far below roof) |
| matmul n=256 | 0.102 | 328.482 | 7.699 | 42.667 | 27.894 | compute-bound | compute-bound |
| matmul n=512 | 0.674 | 398.272 | 4.667 | 85.333 | 33.821 | compute-bound | compute-bound |
| matmul n=1024 | 5.326 | 403.230 | 2.363 | 170.667 | 34.242 | compute-bound | compute-bound |
| matmul n=2048 | 46.032 | 373.214 | 1.093 | 341.333 | 31.693 | compute-bound | compute-bound |
| add N=262,144 | 0.017 | 15.697 | 188.367 | 0.083 | 367.904 | memory-bound | cache-resident (exceeds DRAM roof) |
| add N=1,048,576 | 0.053 | 19.916 | 238.992 | 0.083 | 466.781 | memory-bound | cache-resident (exceeds DRAM roof) |
| add N=4,194,304 | 2.195 | 1.911 | 22.934 | 0.083 | 44.794 | memory-bound | memory-bound |
| add N=16,777,216 | 11.055 | 1.518 | 18.211 | 0.083 | 35.569 | memory-bound | memory-bound |
| add N=33,554,432 | 22.074 | 1.520 | 18.241 | 0.083 | 35.627 | memory-bound | memory-bound |
| CNN batch 1 | 0.199 | 10.354 | 0.899 | 11.514 | 1.756 | memory-bound | overhead/latency-bound (far below roof) |
| CNN batch 128 | 5.820 | 45.381 | 2.153 | 21.078 | 4.205 | memory-bound | overhead/latency-bound (far below roof) |

![Roofline](results/task5_roofline.png)

Classification:

- **Matrix multiplication** has intensity n/6, which grows with n. Large matmuls lie right of the ridge point → **compute-bound**; the best one (n = 1024) reached **403.2 GFLOP/s = 34%** of the theoretical peak. Small matmuls (n = 128) are too short to amortize threading and packing overhead, so they sit well below the roof.
- **Element-wise add** has intensity 1/12 FLOP/byte, far left of the ridge → **memory-bound** at every size. For the largest N (= 33,554,432, 403 MB moved) the achieved bandwidth is **18.2 GB/s (36% of DRAM peak)**. Smaller arrays that fit in L2/L3 cache reach up to **239.0 GB/s**, i.e. they measure cache bandwidth, not DRAM.
- **The project CNN** at batch 1 is far below both roofs: it is **overhead/latency-bound**, not limited by FLOPs or DRAM. Batching moves it up toward the roof, consistent with Task 3.

## 6. Task 6 — Energy and Carbon (CodeCarbon)

CodeCarbon `OfflineEmissionsTracker` (country = POL, power sampled every 1 s) wrapped one full training run and one inference run.

| run | description | duration_s | energy_kwh | cpu_power_w | emissions_kg | energy_per_sample_j | emissions_per_sample_g |
|---|---|---:|---:|---:|---:|---:|---:|
| training_run | 5 epochs on 55000 images | 50.540162 | 0.000472197 | 22.500000 | 0.000299008 | 0.006181 | 1.0873e-06 |
| inference_run | 10000 test images, batch 1 | 2.226022 | 2.82104e-05 | 22.500000 | 1.78636e-05 | 0.010156 | 1.78636e-06 |

- Training: **0.4722 Wh**, **0.2990 g CO₂eq** in 50.5 s.
- Inference: **10.1557 mJ** and **1.7864 µg CO₂eq** per image.
- One training run costs as much energy as about **167,384 single-image inferences**. For a deployed model served millions of times, total inference energy can exceed training energy (Ch. 18.3.4).

Why these are **estimates, not measurements**:

1. On Windows without Intel Power Gadget/RAPL access, CodeCarbon does not read a power meter; it estimates CPU power from the CPU's TDP (often a fixed fraction of TDP) and RAM power from installed memory size. Reported CPU power: **22.5 W**.
2. The estimate is machine-wide, not per-process: background activity is attributed to the workload.
3. Screen, SSD, chipset, cooling and power-supply losses are not counted.
4. Carbon = energy × average grid carbon intensity for Poland (**633 g/kWh** used); real hourly intensity and the laptop's actual electricity source differ.
5. The runs are short, so sampling granularity (1 s) adds relative error.

## 7. Task 7 — PyTorch vs ONNX Runtime

Same model (exported to ONNX opset 17, max |Δlogit| = **1.14e-05**), same inputs, 8 threads for both, 10 warm-up + 100 timed calls, 5 **interleaved** trials. Statistical rule from the protocol: Welch's t-test on per-trial medians (p < 0.05) **and** |difference| > 2 × run-to-run std. A bootstrap 95 % CI of the difference of medians (PyTorch − ORT) is also reported.

| batch_size | pt_median_ms | ort_median_ms | diff_ms | speedup_ort | run_to_run_std_ms | p_value | bootstrap_ci95_low_ms | bootstrap_ci95_high_ms | exceeds_variation |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 0.2717 | 0.0454 | 0.2263 | 5.9857 | 0.0091 | 9.25e-08 | 0.2235 | 0.2262 | True |
| 64 | 2.7432 | 0.3821 | 2.3611 | 7.1785 | 0.0529 | 2.395e-08 | 2.3443 | 2.3674 | True |

![Runtime comparison](results/task7_runtime_comparison.png)

- batch 1: **ONNX Runtime is faster** by 0.2263 ms (5.99× PT/ORT); the gap is larger than 2× the run-to-run std (0.0091 ms) and p = 9.25e-08 < 0.05 → **the difference is real**.
- batch 64: **ONNX Runtime is faster** by 2.3611 ms (7.18× PT/ORT); the gap is larger than 2× the run-to-run std (0.0529 ms) and p = 2.39e-08 < 0.05 → **the difference is real**.

## 8. Main Conclusions

1. Benchmarks are only meaningful with a fixed protocol: warm-up, repetitions, trials, fixed threads, controlled power state and recorded environment.
2. Batch-1 latency must be reported as percentiles; the tail (p99) is 1.1× the median and the first call is 15× slower than steady state.
3. Batching raises throughput up to batch 1; beyond that the CPU is saturated.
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
