# Lab 9 — Benchmark Protocol

**Student:** Kyrylo  
**Student ID:** 71608  
**Written before any measurement was collected.** The script `src/lab09.py` implements exactly this protocol; all deviations are recorded automatically in `results/environment.json` and in `report.md`.

## 1. Purpose

Measure how fast the project Fashion-MNIST CNN runs at inference on this laptop CPU, how it scales with batch size and thread count, where the hardware limits are (roofline), how much energy/carbon training and inference cost, and whether ONNX Runtime is really faster than PyTorch.

## 2. System Under Test (Ch. 12.4 — benchmark components)

| Component | Definition |
|---|---|
| Workload | Single-sample (batch = 1) inference of the project CNN (Lab 3 CNN: Conv16 → Conv32 → FC10, ~20k params) |
| Model | `lab08/project/results/baseline.pt` (trained in Lab 8, frozen, `eval()` mode) |
| Input data | Real Fashion-MNIST test images, normalized with the train-split statistics of the project pipeline; sample order fixed by seed 42 |
| Framework / runtime | PyTorch (eager, `torch.inference_mode`), ONNX Runtime `CPUExecutionProvider` (Task 7) |
| Hardware | Laptop CPU only, no GPU; CPU model, cores, frequency, RAM recorded automatically |
| Software | Python, PyTorch, ONNX Runtime, CodeCarbon versions recorded automatically |

## 3. Metrics

| Metric | Definition |
|---|---|
| Latency | Wall-clock time of one forward call measured with `time.perf_counter_ns()`, in ms |
| Latency percentiles | p50 (median), p95, p99 over the measured repetitions; mean and std reported only as context |
| Throughput | samples / s = batch size / median batch latency |
| Speedup | median latency with 1 thread / median latency with k threads; compared against ideal linear speedup = k |
| Achieved FLOP/s | `2·n³ / time` for an n×n FP32 matrix multiplication |
| Achieved bandwidth | `3·4·N / time` bytes/s for an element-wise FP32 add of N elements (2 reads + 1 write, 4 bytes each) |
| Energy / carbon | kWh and kg CO₂eq estimated by CodeCarbon (offline mode, country = Poland) |

## 4. Measurement Rules

1. **Seed 42** for Python, NumPy and PyTorch; the same input samples are used for every configuration.
2. **Warm-up: 10 iterations** discarded before every measured configuration (they are still recorded separately to study cold start).
3. **Repetitions: 100 timed iterations** per configuration.
4. **Trials:** the 100-repetition measurement is repeated **5 times**; spread across trials is the run-to-run variation used in Task 7.
5. **Threads:** fixed to the number of physical cores for Tasks 2, 3 and 7 (`torch.set_num_threads`, ORT `intra_op_num_threads` set to the same value); varied only in Task 4.
6. **Synchronous timing:** CPU only, so no device synchronization is needed; one forward call per timed iteration.
7. **No I/O inside the timed region:** inputs are prepared in memory before timing; outputs are not written to disk.
8. **Roofline kernels:** matrix multiplication sizes `[128, 256, 512, 1024, 2048]`, element-wise add with several sizes N (from cache-resident to far larger than the last-level cache); 3 warm-up calls and at least 10 timed calls per size; median time is used.
9. **Fair runtime comparison (Task 7):** same model, same inputs, same thread count, same warm-up/repetition counts; PyTorch and ONNX Runtime trials are **interleaved** (PT, ORT, PT, ORT, …) so slow drift (thermal, background load) affects both equally.
10. **Statistical decision rule (Task 7):** the difference is called real only if (a) Welch's t-test over per-trial medians gives p < 0.05 **and** (b) the absolute difference of medians is larger than twice the larger run-to-run standard deviation.

## 5. Controlled Conditions Checklist

| Item | Required state | How it is checked |
|---|---|---|
| Power | Laptop plugged in | `psutil.sensors_battery().power_plugged`, recorded |
| Power plan | Default plan, not changed during the run (all configurations measured under the same plan) | read with `powercfg`, recorded in the report |
| Other applications | Closed (browser, IDE indexing, games, updates) | CPU load sampled for 2 s before benchmarking, recorded |
| Thermal state | Machine idle ≥ 1 min before start, not on a soft surface | manual |
| Network-dependent work | None during timing (dataset already downloaded) | manual |
| Background training | None | manual |
| Repetition | Whole script can be rerun; outputs are regenerated | `python lab09/src/lab09.py` |

## 6. Known Threats to Validity (Ch. 12.9)

- Turbo boost and thermal throttling make CPU frequency vary over time; trials and interleaving reduce but do not remove this.
- Python and framework dispatch overhead dominate for such a small model, so batch-1 results describe the software stack as much as the hardware.
- OS scheduling noise produces a long latency tail; this is why p95/p99 are reported, not only the mean.
- Published CPU peaks are theoretical; real sustained peaks are lower.
- CodeCarbon on Windows without hardware power counters falls back to TDP-based estimates, so energy numbers are estimates, not measurements.
