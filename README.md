# Final Project: BERT-Medium Accelerator

## Additional Comment

### What is accelerated

| Part | Where | How |
|---|---|---|
| FULLY_CONNECTED, BATCH_MATMUL | NPU (`Platform/hw/srcs/NPU.v`, `bert_*.v`) | 64x64-tile int8 matrix engine, 4x4 processing elements with 4 MACs each, AXI burst DMA for operands and results, requantization in hardware |
| TRANSPOSE of the attention heads | NPU | DMA row copy |
| ADD, SUB, MUL, SQUARED_DIFFERENCE, MEAN, SOFTMAX | CPU (`Platform/sw/project/bert_ops.cc`) | Bit-exact fast paths for the int8 reference kernels (lookup tables, a single-add form of the double-rounding requantization, reuse of repeated rows) |
| Encoder-level skipping | CPU (`Platform/sw/project/bert_plan.cc`) | See "Dynamic skipping" below |

All TFLM changes are in `Platform/sw/tflm_patches`; nothing under `tflite-micro/` is modified. The model file is the provided `bert_medium_int8.tflite`, unchanged, and the memory layout is the default one.

### Dynamic skipping

Every decision below is taken from the model's constants and graph structure, never from input values, so all inputs (including hidden test cases) follow the same path and produce the same bytes as the reference kernels.

1. **Constant attention scores.** In 6 of the 8 layers the scalar MUL that rescales the attention scores maps all 256 possible int8 inputs to the same value. For those layers the Q and K projections, their transposes and Q.K^T are skipped, the mask/bias ADDs and the SOFTMAX are evaluated for a single row, and because every query row of every head then has the same probabilities, P.V is computed for one row and copied.
2. **[CLS] only after the last attention.** The graph reads only token 0 of the last layer (STRIDED_SLICE before the pooler), so the row-wise ops after the last layer's attention process one row.

### Processing done in Prepare (AllocateTensors)

- `MUL` Prepare evaluates each attention-score scaling op for all 256 inputs to find the constant layers used by item 1 above (`bert::PrepareMul`). At run time the op is evaluated for all 256 inputs again before the result is relied on.
- No weights are rearranged or copied, and no other tables are built in Prepare.

### Results on the Arty A7-100T (65 MHz, post-route WNS +0.131 ns)

| | Cycles per inference | Time per inference |
|---|---|---|
| Provided software-only reference (from the spec) | about 52.6e9 | about 810 s |
| This design, public test cases | about 4.1e8 | about 6.4 s |

All five public test cases pass. The cycle count varies slightly with the input (4.10e8 to 4.20e8 on the public cases) because repeated rows are reused.

### Build options (`APP_DEFINES` in `Platform/sw/project.mk`)

- `-DBERT_PRINT_METRICS` print NPU and fast-path counters after every test case (off by default so the output matches the reference format).
- `-DBERT_NO_SHORTCUTS` disable the dynamic skipping.
- `-DBERT_REFERENCE_OPS` use the TFLM reference kernels for the element-wise ops (also disables the skipping).
- `-DBERT_VERIFY_FAST` run every fast path next to its reference kernel and report any difference.

### Verification tools (`Platform/sw/tools`, not part of the firmware)

- `run_host_test.sh` randomized bit-exactness test of the fast kernels against the TFLM reference kernels on the host.
- `run_emu.sh` runs `build/sw/main.bin` in an RV32IM instruction-level emulator with a behavioural NPU model (no board needed).
- `diff_test.sh` compares the default build against the reference-kernel build on synthetic inputs (random token ids, several mask shapes) in the emulator.
- `board_run.py` programs the FPGA, uploads the firmware and runs the `t` menu entry without keyboard interaction.
