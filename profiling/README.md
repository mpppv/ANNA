# BERT-Medium profiling on the Arty A7-100T

The final design averaged 664.12 **ms** per inference, down from 810.07 **seconds** on the original software baseline. That is a 1,219.75× speedup. All eight firmware builds passed all five public cases.

## Versions assessed

| Stage | Source commit | Clock | Mean inference time | Speedup over previous stage | Speedup over baseline |
|---|---|---:|---:|---:|---:|
| `baseline` | `5ace82f` | 65 MHz | 810,067.29 ms | — | 1.00× |
| `matrix` | `2ae6321` | 80 MHz | 40,986.04 ms | 19.76× | 19.76× |
| `fast` | `2ae6321` | 80 MHz | 1,074.18 ms | 38.16× | 754.13× |
| `final` | `2ae6321` | 80 MHz | 664.12 ms | 1.62× | 1,219.75× |

The [original baseline](data/baseline/setup.json) ran BERT on the CPU. The other three stages shared the same 80 MHz FPGA design and firmware source. Compiler flags determined which optimisations were active. The baseline comparison therefore includes the clock change as well as hardware and software improvements.

## Where inference time went

- **Baseline.** Fully connected layers and batch matrix multiplication accounted for **93.50%** of profiled cycles. These were the main targets for acceleration.
- **Matrix acceleration.** `-DBERT_REFERENCE_OPS` retained NPU matrix operations and DMA transfers. Arithmetic, mean and softmax still used reference kernels and together accounted for **98.25%** of profiled cycles.
- **Fast kernels.** `-DBERT_NO_SHORTCUTS` enabled optimised CPU and NPU kernels while retaining the full encoder workload. Inference became **38.16×** faster with the same number of matrix multiply–accumulate operations (MACs).
- **Final design.** The default settings also enabled the encoder plan, which skips redundant attention calculations and reuses packed data. NPU matrix work fell from 3.274 to 2.330 billion MACs per case, a **28.84%** reduction. Fully connected layers remained the largest cost at **51.94%** of profiled cycles.

## Measurement method

Each stage ran cases 0–4 in order, once with plain firmware for latency and once with `-DBERT_PROFILE` for the operator breakdown. The runner read the CPU’s 64-bit cycle counter immediately before and after `interpreter.Invoke()`. The interval included CPU execution, data transfers and waits for the NPU. Model preparation, input loading, output checks and serial printing took place outside it.

Dividing cycles by 65,000 for the baseline or 80,000 for the other stages gives milliseconds. Speedups use the **plain elapsed time for all five cases**. The final design was 61.71× faster than `matrix`, which already used the NPU.

## How to read the tables

- [summary.csv](data/summary.csv) gives each stage’s clock, pass counts, plain timing totals, means and ranges. `speedup_vs_first` uses the software baseline. `speedup_vs_previous` uses the preceding row. `profile_delta_pct` is the signed percentage change from plain to profiled cycles.
- [samples.csv](data/samples.csv) pairs plain and profiled measurements by stage and case number. It also records the two classifier outputs, NPU matrix MACs, tiles and element-wise operations (`map_ops`). Blank NPU fields in both tables mean the CPU baseline had no corresponding counters.
- [groups.csv](data/groups.csv) gives each group’s mean time and share of all profiled cycles across the five cases.
- [operators.csv](data/operators.csv) breaks each case down by operator type. Calls include those that skip work. Adding the cycles for one stage and case, including `UNATTRIBUTED` for time outside operator events, gives the corresponding `profile_cycles` in `samples.csv`.

## What changed

- `Platform/sw/app/operator_profiler.h` added TensorFlow Lite Micro callbacks to count calls and accumulate cycles by operator type. `Platform/sw/app/tflm_runner.cc` attached the profiler, reset it before each case and printed the results afterwards. The profiled baseline used these callbacks with the original `5ace82f` runner. The plain baseline retained the original runner. Both used the missing `project.mk` settings supplied for BERT-Medium and an 8,000,000-byte tensor arena.

- `Platform/sw/project/bert_accel.cc` added a 64-bit MAC counter that resets before each case. The packed and unpacked paths count rows × columns × depth once per matrix submitted to the NPU, excluding padding. `Platform/sw/project/bert_accel.h` declared `PrintMatrixWork`, which `Platform/sw/app/tflm_runner.cc` calls after timing to report MACs, tiles and element-wise operations.
