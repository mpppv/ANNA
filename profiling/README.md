# BERT-Medium profiling on the Arty A7-100T

The final design averaged about **630.2 ms** per inference, down from 810.07 **seconds** on the original software baseline. That is approximately a 1,285× speedup. Both runs at each stage passed all five public cases.

## Versions assessed

| Stage | Source commit | Clock | Mean inference time | Speedup over previous stage | Speedup over baseline |
|---|---|---:|---:|---:|---:|
| `baseline` | `5ace82f` | 65 MHz | 810,067.29 ms | — | 1.00× |
| `matrix` | `2ae6321` | 80 MHz | 40,986.04 ms | 19.76× | 19.76× |
| `fast` | `2ae6321` | 80 MHz | 1,074.18 ms | 38.16× | 754.13× |
| `final` | `6c4ba82` | 80 MHz | ≈630.2 ms | ≈1.70× | ≈1,285× |

The original baseline ran BERT on the CPU. The baseline comparison includes the clock change as well as hardware and software improvements. The three accelerated stages share the same firmware source. `matrix` and `fast` retain the earlier measurements. Only `final` uses the new FPGA pipeline, so the step from `fast` to `final` includes both the firmware shortcuts and the hardware change.

The [board results](../README.md#results-on-the-arty-a7-100t-80-mhz) give a plain `final` time of **3,151 ms** for five cases. The mean and speedups use this whole-millisecond total and are approximate. The separate profiled run took **253,428,254 cycles** (3,167.85 ms, or 633.57 ms per case). The plain log was unavailable, so the tables leave the exact plain cycle counts, individual times, range and profiling overhead blank for `final`.

## Where inference time went

- **Baseline.** Fully connected layers and batch matrix multiplication accounted for **93.50%** of profiled cycles. These were the main targets for acceleration.
- **Matrix acceleration.** `-DBERT_REFERENCE_OPS` retained NPU matrix operations and DMA transfers. Arithmetic, mean and softmax still used reference kernels and together accounted for **98.25%** of profiled cycles.
- **Fast kernels.** `-DBERT_NO_SHORTCUTS` enabled optimised CPU and NPU kernels while retaining the full encoder workload. Inference became **38.16×** faster with the same number of matrix multiply–accumulate operations (MACs).
- **Final design.** The default settings also enabled the encoder plan, which skips redundant attention calculations and reuses packed data. NPU matrix work fell from 3.274 to 2.330 billion MACs per case, a **28.84%** reduction. Fully connected layers remained the largest cost at **54.72%** of profiled cycles.

## Measurement method

Each stage ran cases 0–4 in order, once with plain firmware for latency and once with `-DBERT_PROFILE` for the operator breakdown. The runner read the CPU’s 64-bit cycle counter immediately before and after `interpreter.Invoke()`. The interval included CPU execution, data transfers and waits for the NPU. Model preparation, input loading, output checks and serial printing took place outside it.

Dividing cycles by 65,000 for the baseline or 80,000 for the other stages gives milliseconds. Speedups use the **plain elapsed time for all five cases**. The final design was approximately 65.04× faster than `matrix`, which already used the NPU.

## How to read the tables

- [summary.csv](data/summary.csv) gives each stage’s clock, pass counts, plain timing totals, means and ranges. `speedup_vs_first` uses the software baseline. `speedup_vs_previous` uses the preceding row. `profile_delta_pct` is the signed percentage change from plain to profiled cycles.
- [samples.csv](data/samples.csv) pairs plain and profiled measurements by stage and case number. It also records the two classifier outputs, NPU matrix MACs, tiles and element-wise operations (`map_ops`). Blank NPU fields in both tables mean the CPU baseline had no corresponding counters.
- [groups.csv](data/groups.csv) gives each group’s mean time and share of all profiled cycles across the five cases.
- [operators.csv](data/operators.csv) breaks each case down by operator type. Calls include those that skip work. Adding the cycles for one stage and case, including `UNATTRIBUTED` for time outside operator events, gives the corresponding `profile_cycles` in `samples.csv`.

## What changed

- In `e63b37e`, `Platform/hw/srcs/bert_map.v` began overlapping memory reads, computation and writes for element-wise operations. Compared with the previous `final` run at 80 MHz, the profiled time for arithmetic and mean fell from 187.16 to 153.19 ms per case. Fully connected layers took about 347 ms in both runs.

- `Platform/sw/app/operator_profiler.h` added TensorFlow Lite Micro callbacks to count calls and accumulate cycles by operator type. `Platform/sw/app/tflm_runner.cc` attached the profiler, reset it before each case and printed the results afterwards. The profiled baseline used these callbacks with the original `5ace82f` runner. The plain baseline retained the original runner. Both used the missing `project.mk` settings supplied for BERT-Medium and an 8,000,000-byte tensor arena.

- `Platform/sw/project/bert_accel.cc` added a 64-bit MAC counter that resets before each case. The packed and unpacked paths count rows × columns × depth once per matrix submitted to the NPU, excluding padding. `Platform/sw/project/bert_accel.h` declared `PrintMatrixWork`, which `Platform/sw/app/tflm_runner.cc` calls after timing to report MACs, tiles and element-wise operations.
