#include "bert_accel.h"

#include <algorithm>
#include <stdio.h>
#include "cfu.h"
#include "bert_plan.h"
#include "perf.h"

namespace bert {
namespace {
constexpr int kTile = 64;
unsigned fc_calls, bmm_calls, transpose_calls, tiles;
uint64_t matrix_cycles, transpose_cycles;

uint32_t Pair(int low, int high) {
  return (static_cast<uint32_t>(high) << 16) | (static_cast<uint32_t>(low) & 0xffff);
}

void PrepareDma(void* output, size_t bytes) {
#if defined(__riscv)
  // On THIS SoC fence.i completes a whole-D-cache dirty writeback (MEM.v).
  // Flush destination lines before DMA, including unrelated dirty edge bytes.
  asm volatile(".word 0x0000100f" ::: "memory");
  const uintptr_t end = reinterpret_cast<uintptr_t>(output) + bytes;
  for (uintptr_t line = reinterpret_cast<uintptr_t>(output) & ~uintptr_t(31);
       line < end; line += 32) {
    register uintptr_t addr asm("a0") = line;
    asm volatile(".word 0x0025200f" : "+r"(addr) : : "memory");
  }
  asm volatile("fence rw,rw" ::: "memory");
#endif
}

void Check(uint32_t status) {
  if (status) {
    printf("BERT DMA failed, status=%u\n", unsigned(status));
    __builtin_trap();
  }
}
}  // namespace

bool Enabled() {
#if defined(BERT_CPU_REFERENCE) || defined(CFU_SOFTWARE_DEFINED)
  return false;
#else
  return true;
#endif
}

void Matrix(const tflite::FullyConnectedParams& p, int rows, int cols, int depth,
            const int8_t* a, const int8_t* b, const int32_t* bias, int8_t* c,
            int c_stride) {
  const uint64_t start = perf_get_mcycle64();
  PrepareDma(c, size_t(rows - 1) * c_stride + cols);
  cfu_op6(2, depth, c_stride);
  cfu_op6(3, Pair(p.input_offset, p.weights_offset), p.output_multiplier);
  cfu_op6(4, Pair(p.output_shift, p.output_offset),
          Pair(p.quantized_activation_min, p.quantized_activation_max));
  for (int m = 0; m < rows; m += kTile) {
    for (int n = 0; n < cols; n += kTile) {
      cfu_op6(0, a + m * depth, b + n * depth);
      cfu_op6(1, c + m * c_stride + n, bias ? bias + n : nullptr);
      Check(cfu_op6(5, std::min(kTile, rows - m), std::min(kTile, cols - n)));
      ++tiles;
    }
  }
  matrix_cycles += perf_get_mcycle64() - start;
}

bool TransposeHeads(int outer, int middle, int inner, int bytes,
                    const int8_t* src, int8_t* dst) {
  if (!Enabled() || bytes != 64 || middle < 1 || inner < 1 || middle > 65535) {
    return false;
  }
  // Q and K of a constant-attention layer are never read.
  if (PlanEnabled() && g_plan.dead_scores) return true;
  const uint64_t start = perf_get_mcycle64();
  PrepareDma(dst, size_t(outer) * middle * inner * bytes);
  for (int batch = 0; batch < outer; ++batch) {
    for (int i = 0; i < inner; ++i) {
      cfu_op6(0, src + i * bytes, dst + i * middle * bytes);
      Check(cfu_op6(6, middle, inner * bytes));
    }
    src += middle * inner * bytes;
    dst += middle * inner * bytes;
  }
  ++transpose_calls;
  transpose_cycles += perf_get_mcycle64() - start;
  return true;
}

void RecordFc() { ++fc_calls; }
void RecordBmm() { ++bmm_calls; }
void ResetMetrics() {
  fc_calls = bmm_calls = transpose_calls = tiles = 0;
  matrix_cycles = transpose_cycles = 0;
}
void PrintMetrics() {
  printf("NPU FC=%u BMM=%u transpose=%u matrix tiles=%u\n", fc_calls, bmm_calls,
         transpose_calls, tiles);
  printf("Matrix driver cycles: "); perf_print_cycles(matrix_cycles);
  printf("\nHead transpose cycles: "); perf_print_cycles(transpose_cycles);
  putchar('\n');
}
}  // namespace bert
