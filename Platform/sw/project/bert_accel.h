#ifndef AAML_BERT_ACCEL_H_
#define AAML_BERT_ACCEL_H_

#include <stddef.h>
#include <stdint.h>
#include "tensorflow/lite/kernels/internal/types.h"

// The platform's startup code clears .bss only, but the compiler puts small
// zero-initialized variables in .sbss, which is placed after it and keeps
// whatever the DDR held at power-up. Anything that relies on starting at zero
// must carry this attribute.
#define BERT_ZEROED __attribute__((section(".bss.bert_zeroed")))

namespace bert {
bool Enabled();
// c[m * c_stride + n] = requant(sum_k (a[m][k] + in_off) * (b[n][k] + w_off) + bias[n])
void Matrix(const tflite::FullyConnectedParams& params, int rows, int cols,
            int depth, const int8_t* a, const int8_t* b, const int32_t* bias,
            int8_t* c, int c_stride);
// -DBERT_TRACE: prints one character per accelerator step, so that a hang on
// the board can be located from the last characters received.
void Trace(char c);

// Makes memory safe for the NPU's DMA: writes back everything the CPU has
// dirtied and drops the cached copy of the `bytes` at `output`.
void FlushForDma(void* output, size_t bytes);

// Prepare-time: copies constant FULLY_CONNECTED weights (cols x depth) into
// 4 KB panels of 64 rows x 64 bytes, one per (64-column tile, 64-byte chunk of
// depth), so the NPU can load a panel with a few long bursts. Matrix() uses
// the packed copy whenever one exists for its `b`.
void PackWeights(const int8_t* weights, int cols, int depth,
                 int32_t weights_offset);

// Element-wise engine: out[i] = requant(f(a[i], b[i])), at most 1024 bytes per
// run. Every pointer handed to it must be 4-byte aligned.
//   mode 0: table_a[a] + table_b[b]      mode 1: (a + a_offset) * (b + b_offset)
//   mode 2: (table_a[a] - table_b[b])^2
struct MapOp {
  int mode;
  const int32_t* table_a;  // 256 entries each, indexed by uint8_t(value)
  const int32_t* table_b;
  int32_t a_offset, b_offset;
  int32_t multiplier;
  int shift;
  int32_t out_offset, min, max;
};
bool MapEnabled();
// Flushes the caches for a result of `bytes` at `output` and loads the op.
void MapBegin(const MapOp& op, int8_t* output, size_t bytes);
// Bytes per run and where b comes from: a constant, or the block last loaded.
void MapSetup(int count, const int8_t* b_constant);
void MapLoadB(const int8_t* b);
void MapRun(const int8_t* a, int8_t* out);
// Sum of the bytes the last MapRun wrote.
int32_t MapSum();
void MapEnd();

// Like Matrix(), but leaves the result in the NPU's panel order instead of at
// `tensor`, for the one Matrix() call that then takes `tensor` as its input
// (a FULLY_CONNECTED feeding only another FULLY_CONNECTED). Returns false,
// having done nothing, when the operands do not allow it.
bool MatrixToPanels(const tflite::FullyConnectedParams& params, int rows,
                    int cols, int depth, const int8_t* a, const int8_t* b,
                    const int32_t* bias, const int8_t* tensor);

// The next Matrix()/MatrixToPanels() call may reuse the activation panels
// packed by the previous call when its input is the same tensor: Q, K and V of
// a layer read the same input. Applies to exactly one call.
void ReusePackedInput();

// dst = src (bytes, non-overlapping) by the NPU's row copy. Returns false,
// having done nothing, when the block is not worth it or not supported.
bool CopyBytes(void* dst, const void* src, size_t bytes);
void RecordCpuTranspose(uint64_t cycles);

bool TransposeHeads(int outer, int middle, int inner, int bytes,
                    const int8_t* src, int8_t* dst);
void ResetMetrics();
void PrintMetrics();
#ifdef BERT_PROFILE
void PrintMatrixWork(unsigned sample);
#endif
void RecordFc();
void RecordBmm();
}  // namespace bert
#endif
