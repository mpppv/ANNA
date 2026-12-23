# Final Project: BERT-Medium Accelerator

## Team and Contributions

| Member | GitHub | Contributions |
|---|---|---|
| 陳柏宇 (315553020) | brucechen1203 | Bit-exact CPU kernels for the element-wise ops and SOFTMAX; dynamic skipping (constant attention layers, [CLS]-only tail); NPU element-wise engine (`bert_map.v`) and packed-panel operand loader (`bert_packed_loader.v`); matrix engine widened from 4x4 to 4x8 with four requantizers and a buffered result writer (`bert_row_writer.v`); `fence.i` D-cache invalidation for DMA (`dcache_pro.v`); NPU self-test, RTL testbench, emulator and board test scripts; board verification |
| 黎裴方東 (314561001) | henrynctu-alt | Pipelined element-wise engine (`bert_map.v`: AXI read, compute and write overlap). Original NPU matrix engine (`NPU.v`, `bert_array.v`, `bert_pe.v`, `bert_quant.v`, `bert_panel_loader.v`, `bert_read_row.v`, `bert_write_row.v`, the last one since replaced by `bert_row_writer.v`): 4x4 array of dot-4 processing elements, AXI burst DMA, hardware requantization; FULLY_CONNECTED, BATCH_MATMUL and head TRANSPOSE offload to the NPU |
| mpppv | mpppv | Raised the CPU clock from 65 to 80 MHz by optimising instruction queue writes (`lB_queue.v`), load/store alignment checks (`EX_MEM_Reg.v`, `MEM.v`, `Backend_top.v`), D-cache indexing and writes (`dcache_pro.v`, `data_block32B.v`), branch redirects and return prediction (`PipelineCtrl.v`, `RAS.v`, `Register.v`, `Backend_top.v`), operand forwarding (`Exec.v`, `Backend_top.v`) and ALU subtraction (`ALU_top.v`). Implemented operator-level profiling and NPU MAC counting. Profiled four configurations of the BERT-Medium implementation on the FPGA, from the original software baseline to the fully optimised design. Analysed inference latency, operator execution time and computational workload. See the [profiling report](profiling/README.md). |

## Additional Comment

### What is accelerated

| Part | Where | How |
|---|---|---|
| FULLY_CONNECTED, BATCH_MATMUL | NPU (`Platform/hw/srcs/NPU.v`, `bert_*.v`) | Output-stationary int8 matrix engine, 4x8 processing elements with 4 MACs each (128 MACs per cycle), tiles of 64 rows x 128 columns, four requantizers. The next chunk of operands is loaded while the current one is computed, and a result row is written while the next one is requantized (`bert_row_writer.v`) |
| FULLY_CONNECTED operand loading | NPU (`bert_packed_loader.v`) | Weights (once, in Prepare, by the CPU) and activations (per call, by the NPU's row-copy DMA) are laid out as contiguous panels (64 activation rows or 128 weight rows of 64 bytes), so a panel is read with bursts of up to 256 beats instead of one 16-beat burst per row. Q, K and V of a layer share one packed input |
| ADD, SUB, MUL, SQUARED_DIFFERENCE | NPU (`bert_map.v`) | Element-wise engine, four bytes per cycle (four lanes, each with its own copy of the lookup tables): table lookup or 9x9 multiply, the same double-rounding requantization. Reading, computing and writing overlap: independent read and write controllers, results buffered in a block RAM, write bursts started as soon as enough words are ready; also reports each row's sum |
| MEAN | CPU, using the row sums reported by the NPU | Lookup of the output value from the row sum (table built in Prepare) instead of software floating point |
| TRANSPOSE of the attention heads, large RESHAPE copies | NPU | DMA row copy: one row is written while the next is read |
| SOFTMAX | CPU (`Platform/sw/project/bert_ops.cc`) | Bit-exact fast path: the exponentials come from a table, each distinct value of a row is computed only once, and a row identical to an earlier one reuses its result |
| RSQRT, remaining element-wise cases | CPU (`Platform/sw/project/bert_ops.cc`) | Bit-exact fast paths for the int8 reference kernels (lookup tables, a single-add form of the requantization, reuse of repeated rows and values) |
| Cache maintenance around the NPU's DMA | CPU D-cache (`dcache_pro.v`) | One `fence.i` writes back and invalidates the whole cache, instead of a loop over every 32-byte line. See "D-cache and DMA" below |
| Clock | CPU pipeline, NPU array | 65 to 80 MHz by shortening the CPU's critical paths, plus one more register stage in front of the NPU's multipliers. See "80 MHz timing" below |
| Encoder-level skipping | CPU (`Platform/sw/project/bert_plan.cc`) | See "Dynamic skipping" below |

All TFLM changes are in `Platform/sw/tflm_patches`; nothing under `tflite-micro/` is modified. The model file is the provided `bert_medium_int8.tflite`, unchanged. The AXI interface, block design, constraints, `build_SoC.tcl` and the linker script are unchanged; the NPU only uses its existing AXI master (bursts stay within 4 KB pages and 256 beats).

### Dynamic skipping

Every decision below is taken from the model's constants and graph structure, never from input values, so all inputs (including hidden test cases) follow the same path and produce the same bytes as the reference kernels.

1. **Constant attention scores.** In 6 of the 8 layers the scalar MUL that rescales the attention scores maps all 256 possible int8 inputs to the same value. For those layers the Q and K projections, their transposes and Q.K^T are skipped, the mask/bias ADDs and the SOFTMAX are evaluated for a single row, and because every query row of every head then has the same probabilities, P.V is computed for one row. When all probabilities of that row are equal as well (checked at run time; true for this model), P.V is that constant times the column sums of V, so V is summed right after its projection instead of being reshaped, transposed and multiplied; otherwise the general path runs.
2. **[CLS] only after the last attention.** The graph reads only token 0 of the last layer (STRIDED_SLICE before the pooler), so the row-wise ops after the last layer's attention process one row.

#### Effect of the skipping

Default build against `-DBERT_NO_SHORTCUTS`, run in the RV32IM emulator (`Platform/sw/tools/rvemu.c`, behavioural NPU model). Values are the average per inference over the five public test cases. CPU instruction counts are not board cycles, and the emulator does not model NPU time; the last rows are measured on the board (Arty A7-100T, 80 MHz).

| Per inference | Without skipping | With skipping | Reduction |
|---|---|---|---|
| CPU instructions | 8.33 M | 5.83 M | -30% |
| NPU MACs | 3.27 G | 2.33 G | -29% |
| NPU matrix tiles (64x128) | 837 | 505 | -40% |
| NPU transposes | 32 | 14 | -56% |
| NPU element-wise DMA | 10.6 MB | 7.9 MB | -25% |
| **Board cycles** | 82.18 M | 50.43 M | -39% (1.63x) |
| **Board time, five public cases** | 5136 ms | 3151 ms | -39% |
| Golden test | 5/5 PASS | 5/5 PASS | outputs identical |

FC (50) and BATCH_MATMUL (16) calls per inference are the same in both builds; in the constant layers the skipped calls return before starting the NPU.

### Custom memory layout

**This design uses a custom memory layout for the FULLY_CONNECTED weights.** The model architecture and the `.tflite` file are unchanged (the provided `bert_medium_int8.tflite` and its converted header are used as is), so no modified model file is uploaded. Instead, the weights are repacked once at start-up, during Prepare (`AllocateTensors`), into the panel order described below. This happens before, and outside, the timed `Invoke()`; it depends only on the model's constant weights, never on input data, and does not change any value.

### Build configuration

`Platform/sw/project.mk` is tracked in git (it is ignored in the template), so a fresh clone builds the BERT inference with `make prog && make run` without extra setup: model `bert_medium_int8.tflite`, profile `bert_stream_fe` (prints `bert_medium_classifier`), tensor arena 8000000 bytes.

### Processing done in Prepare (AllocateTensors)

- `FULLY_CONNECTED` Prepare copies each constant weight tensor into the panel order the NPU loads (`bert::PackWeights`): 128 rows x 64 bytes per panel, one panel per 128 output channels and 64 bytes of depth. The copies (about 24 MB) live in a static pool in `.bss`; the values are unchanged.
- `MUL` Prepare evaluates each attention-score scaling op for all 256 inputs to find the constant layers used by the dynamic skipping (`bert::PrepareMul`). At run time the op is evaluated for all 256 inputs again before the result is relied on.
- `MEAN` Prepare records, for each op, the row sum at which every output value starts (`bert::PrepareMean`), using exact evaluations of the reference kernel's own expression.

### Results on the Arty A7-100T (80 MHz)

Post-route timing: WNS +0.146 ns, WHS +0.013 ns, no failing endpoints. NPU utilization: 8510 LUTs, 4119 FFs, 58 RAMB18, 196 DSP48.

| | Cycles per inference | Time per inference |
|---|---|---|
| Provided software-only reference (from the spec) | about 52.6e9 | about 810 s |
| This design, public test cases | 4.99e7 to 5.16e7 | 0.62 to 0.65 s (3151 ms for the five) |

All five public test cases pass. The cycle count varies slightly with the input (reuse of repeated rows in the CPU kernels).

#### Progress

Board measurements of the five public cases (total), all 5/5 PASS:

| Version | Clock | Total time |
|---|---:|---:|
| Element-wise engine, long operand bursts and encoder-level skipping, 4x4 matrix engine | 65 MHz | 8988 ms |
| Four-lane element-wise engine, activations packed by the NPU | 65 MHz | 7736 ms |
| MEAN from row sums, RESHAPE copies by the NPU | 65 MHz | 7093 ms |
| P.V from column sums of V, reuse of SOFTMAX rows | 65 MHz | 6366 ms |
| 4x8 matrix engine, 64x128 tiles, double-buffered result writer | 65 MHz | 4208 ms |
| `fence.i` invalidates the D-cache, SOFTMAX computes each distinct value once | 65 MHz | 3990 ms |
| CPU critical paths shortened | 75 MHz | 3512 ms |
| Further CPU critical paths shortened, register stage in front of the NPU multipliers | 80 MHz | 3321 ms |
| Element-wise engine pipelined (read, compute and write overlap) | 80 MHz | 3151 ms |

### D-cache and DMA

`fence.i` writes back every dirty line of the D-cache; in this design it also invalidates the whole cache (`dcache_pro.v`). One `fence.i` before each NPU command therefore replaces flushing every 32-byte line of the result. Because of this the firmware needs the bitstream built from the same tree.

### Build options (`APP_DEFINES` in `Platform/sw/project.mk`)

- `-DBERT_PRINT_METRICS` print NPU and fast-path counters after every test case (off by default so the output matches the reference format).
- `-DBERT_NO_SHORTCUTS` disable the dynamic skipping.
- `-DBERT_REFERENCE_OPS` use the TFLM reference kernels for the element-wise ops (also disables the skipping).
- `-DBERT_VERIFY_FAST` run every fast path (including the NPU's element-wise engine) next to its reference kernel and report any difference.
- `-DBERT_NO_MAP` keep the element-wise ops on the CPU; `-DBERT_NO_PACKED` use the row-by-row operand loader.
- `-DBERT_PROFILE` print cycles per operator type and the NPU matrix work after every test case (see the [profiling report](profiling/README.md)).
- `-DBERT_TRACE` print one character per accelerator step (locates a hang on the board).

### Verification tools (not part of the firmware)

- Lab menu entry `n` (NPU self-test, `Platform/sw/project/npu_selftest.cc`): runs every NPU command and the kernel paths built on them on pseudo-random data on the board and compares with a CPU reference.
- `Platform/hw/sim/run_sim.sh`: RTL simulation of `NPU.v` (Icarus Verilog) against a Python reference model, with an AXI memory model that randomizes latency and back-pressure.
- `Platform/hw/sim/run_dcache_sim.sh`: unit test of the D-cache with random loads, stores, flushes, fences and DMA writes against a reference memory.
- `Platform/sw/tools/run_host_test.sh`: randomized bit-exactness test of the CPU kernels against the TFLM reference kernels on the host.
- `Platform/sw/tools/run_emu.sh`: runs `build/sw/main.bin` in an RV32IM instruction-level emulator with a behavioural NPU model (no board needed). Memory outside the image starts as garbage and misaligned accesses are reported, as on the board. `RVEMU_JUNK=<word>` sets that garbage pattern; `RVEMU_UNINIT=1` lists every load from memory that was never written.
- `Platform/sw/tools/diff_test.sh`: compares the default build against the reference-kernel build on synthetic inputs (random token ids, several mask shapes) in the emulator.
- `Platform/sw/tools/board_run.py [--selftest]`: programs the FPGA, uploads the firmware and runs the inference (or the self-test) without keyboard interaction.

### Note on zero-initialized variables

The startup code clears `.bss` only, while the compiler places zero-initialized variables of 8 bytes or less in `.sbss`, which the linker script puts after `__bss_end` (and the script has no `.init_array`, so a constructor cannot clear it either). Such variables start with whatever the DDR holds at power-up.

- All state of this project that must start at zero is placed in `.bss` explicitly (`BERT_ZEROED` in `bert_accel.h`).
- The C library's and TFLM's small statics in that region (`__malloc_top_pad`, malloc statistics, `errno`, `__fdlib_version`, TFLM's error reporter pointer) are zeroed at the start of the TFLM menu entry (`ClearSmallBss` in `Platform/sw/project/sbss_init.cc`). Without this, on a board whose DDR is not zero, `malloc` fails and `printf("%f")` prints `Actual=0.` followed by NUL bytes instead of the digits; the PASS/FAIL check itself is not affected.

### 80 MHz timing and verification

Changes to the CPU allowed the clock to achieve 80 MHz.

- In [lB_queue.v](Platform/hw/srcs/sources_1/imports/lB_queue.v), the queue's write enable used to depend on the late D-cache hit decision. The new registers `pending` and `write_data` delay the array write by one cycle. If the new entry is already at the head, `data_o` forwards `write_data` immediately.
- In [EX_MEM_Reg.v](Platform/hw/srcs/sources_1/imports/EX_MEM_Reg.v), `r_plain_aligned` records whether a load or store fits in one word. In `MEM.v`, `dispatch_is_fast` now combines `reg_plain_aligned_i`, `reg_mem_cacheable_i` and `req_p`, removing the alignment check from the cache lookup path.
- In [Backend_top.v](Platform/hw/srcs/sources_1/imports/Backend_top.v), `redirect_valid_o` now combines `redirect_flush` with `ras_candidate & ~ras_block`. This lets the CPU resolve a branch in parallel with the return address prediction while keeping the branch redirect's priority.
- In [lB_queue.v](Platform/hw/srcs/sources_1/imports/lB_queue.v), `wr_ptr` now advances when `pending` commits the write. This keeps the late D-cache hit decision off the pointer's enable path.
- In [Register.v](Platform/hw/srcs/sources_1/imports/Register.v), `link_data_o` selects between `x1` and `x5`, the only registers used for return prediction. This shortens the half-cycle path to `id_jalr_target`.
- In [dcache_pro.v](Platform/hw/srcs/sources_1/imports/dcache_pro.v), the state machine uses one-hot encoding. Cache misses and `fence.i` scans share `saved_idx`, so `cache_idx_i` selects between just two indices.
- In [data_block32B.v](Platform/hw/srcs/sources_1/imports/data_block32B.v), `store_q` and `fill_q` delay BRAM writes by one cycle. The bypass forwards the bytes selected by `byte_we` immediately.
- In [Exec.v](Platform/hw/srcs/sources_1/imports/Exec.v), `match_mem` and `match_wb` capture register-number comparisons before execution. Forwarding still gives MEM priority over WB.
- In [ALU_top.v](Platform/hw/srcs/sources_1/imports/ALU_top.v), subtraction now computes `a - b` directly. Tying `invB` low removes conditional negation from the barrel shifter's input path.

- In [bert_pe.v](Platform/hw/srcs/bert_pe.v), the operands are registered once more inside the DSP blocks, because at 75 MHz the worst path ran from the operand RAMs straight into the multipliers.

The same design at each clock (before the element-wise engine was pipelined), five public cases:

|  | 65 MHz | 75 MHz | 80 MHz |
|---:|---:|---:|---:|
| Cycles | 259364936 | 263474732 | 265686514 |
| Time (ms) | 3990 | 3512 | 3321 |
| Post-route WNS / WHS | +0.398 / +0.006 ns | +0.128 / +0.012 ns | +0.073 / +0.017 ns |

The cycle count rises slightly because the DDR memory does not get faster with the CPU clock. The 65 MHz run used the build with counters (`-DBERT_PRINT_METRICS`).

The 80 MHz CPU was compared with the 75 MHz CPU in lockstep RTL simulation, checking the CPU's bus and NPU outputs on every cycle: the complete BERT firmware with the five public cases (271 million cycles) and 17 random programs (26 million cycles) showed no difference.
