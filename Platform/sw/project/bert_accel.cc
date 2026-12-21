#include "bert_accel.h"

#include <algorithm>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "cfu.h"
#include "bert_ops.h"
#include "bert_plan.h"
#include "perf.h"

namespace bert {
namespace {
constexpr int kTile = 64;
BERT_ZEROED unsigned fc_calls, bmm_calls, transpose_calls, tiles;
BERT_ZEROED uint64_t matrix_cycles, transpose_cycles, map_cycles, map_start;
BERT_ZEROED unsigned map_ops;
#ifdef BERT_PROFILE
// Logical MACs requested by matrix commands, excluding tile and SIMD padding.
BERT_ZEROED uint64_t matrix_macs;
#endif

BERT_ZEROED int map_mode;

// ---- packed panels ---------------------------------------------------------
const int kPanel = kTile * kTile;  // bytes: 64 rows of 64
// A packed tile covers 64 rows of the activations and 128 output columns, so
// the weights come in panels of 128 rows of 64 bytes.
const int kWeightTile = 2 * kTile;
const int kWeightPanel = kWeightTile * kTile;
struct PackedWeights {
  const int8_t* weights;
  int cols, depth;
  int8_t* panels;  // [column tile][chunk][row][byte]
};
const int kMaxPacked = 128;
PackedWeights packed_weights[kMaxPacked];
BERT_ZEROED int packed_count;
// The packed copies live in a static pool rather than on the heap: the pool
// is in .bss (not part of the uploaded image), and newlib's allocator keeps
// state in .sbss, which this platform does not clear.
const size_t kWeightPool = 25u * 1024 * 1024;
alignas(4096) int8_t weight_pool[kWeightPool];
BERT_ZEROED size_t weight_pool_used;
// Scratch for the activations of one call, in the same panel order.
const int kMaxActivationPanels = 64;
alignas(4096) int8_t activation_panels[kMaxActivationPanels * kPanel];
// Output of MatrixToPanels: the tensor `panel_tensor` (rows x cols), already in
// panel order for the Matrix() call that consumes it. Written only by the NPU.
alignas(4096) int8_t output_panels[kMaxActivationPanels * kPanel];
BERT_ZEROED const int8_t* panel_tensor;
BERT_ZEROED int panel_rows, panel_cols;
BERT_ZEROED uint64_t pack_cycles;

const PackedWeights* FindPacked(const int8_t* weights, int cols, int depth) {
  for (int i = 0; i < packed_count; ++i) {
    const PackedWeights& p = packed_weights[i];
    if (p.weights == weights && p.cols == cols && p.depth == depth) return &p;
  }
  return nullptr;
}

// Copies rows x depth bytes into panels[tile][chunk][row][byte], tile_rows rows
// to a panel; bytes past `depth` in the last chunk get `pad`, which the NPU's
// offset turns into 0.
void PackPanels(const int8_t* source, int rows, int depth, int8_t pad,
                int tile_rows, int8_t* panels) {
  const int panel = tile_rows * kTile;
  const int chunks = (depth + kTile - 1) / kTile;
  for (int r = 0; r < rows; ++r) {
    const int8_t* row = source + r * depth;
    int8_t* base =
        panels + (r / tile_rows) * chunks * panel + (r % tile_rows) * kTile;
    for (int k = 0; k < chunks; ++k) {
      const int bytes = depth - k * kTile < kTile ? depth - k * kTile : kTile;
      int8_t* dst = base + k * panel;
      const int8_t* src = row + k * kTile;
      if (bytes == kTile && (reinterpret_cast<uintptr_t>(src) & 3) == 0) {
        typedef uint32_t __attribute__((may_alias)) Word;
        const Word* from = reinterpret_cast<const Word*>(src);
        Word* to = reinterpret_cast<Word*>(dst);
#pragma GCC unroll 16
        for (int w = 0; w < kTile / 4; ++w) to[w] = from[w];
        continue;
      }
      memcpy(dst, src, bytes);
      if (bytes < kTile) memset(dst + bytes, pad, kTile - bytes);
    }
  }
}

uint32_t Pair(int low, int high) {
  return (static_cast<uint32_t>(high) << 16) | (static_cast<uint32_t>(low) & 0xffff);
}

BERT_ZEROED uint64_t dma_prep_cycles;
BERT_ZEROED unsigned dma_prep_calls;

// Makes memory and cache agree before the NPU reads its inputs and writes
// `output`. On this SoC fence.i writes back every dirty line of the D-cache and
// then invalidates all of it (dcache_pro.v), so nothing stale is left for any
// address, in about a thousand cycles. Needs the bitstream built from this
// tree: with the original cache, fence.i does not invalidate.
void PrepareDma(void* output, size_t bytes) {
  (void)output;
  (void)bytes;
#if defined(__riscv)
  const uint64_t prep_start = perf_get_mcycle64();
  asm volatile(".word 0x0000100f" ::: "memory");
  asm volatile("fence rw,rw" ::: "memory");
  ++dma_prep_calls;
  dma_prep_cycles += perf_get_mcycle64() - prep_start;
#endif
}

void Check(uint32_t status) {
  if (status) {
    printf("BERT DMA failed, status=%u\n", unsigned(status));
    __builtin_trap();
  }
}
}  // namespace

void Trace(char c) {
#ifdef BERT_TRACE
  putchar(c);
  fflush(stdout);
#else
  (void)c;
#endif
}

void FlushForDma(void* output, size_t bytes) { PrepareDma(output, bytes); }

bool Enabled() {
#if defined(BERT_CPU_REFERENCE) || defined(CFU_SOFTWARE_DEFINED)
  return false;
#else
  return true;
#endif
}

void PackWeights(const int8_t* weights, int cols, int depth,
                 int32_t weights_offset) {
#if !defined(BERT_NO_PACKED)
  if (!Enabled() || cols < 1 || depth < 1 || depth > 65535 ||
      weights_offset < -127 || weights_offset > 128 ||
      FindPacked(weights, cols, depth) || packed_count == kMaxPacked) {
    return;
  }
  const int tiles = (cols + kWeightTile - 1) / kWeightTile;
  const int chunks = (depth + kTile - 1) / kTile;
  const size_t bytes = size_t(tiles) * chunks * kWeightPanel;
  if (bytes > kWeightPool - weight_pool_used) {
    return;  // Matrix() falls back to the unpacked path
  }
  int8_t* panels = weight_pool + weight_pool_used;
  weight_pool_used += bytes;
  PackPanels(weights, cols, depth, int8_t(-weights_offset), kWeightTile, panels);
  packed_weights[packed_count++] = {weights, cols, depth, panels};
#else
  (void)weights; (void)cols; (void)depth; (void)weights_offset;
#endif
}

namespace {
// One packed-operand run: every 64x128 tile of rows x cols. The result goes to
// c (rows `c_stride` apart) or, with `to_panels`, straight into output_panels
// in the layout the next FULLY_CONNECTED wants for its input.
void RunPackedTiles(const tflite::FullyConnectedParams& p, int rows, int cols,
                    int depth, const int8_t* a_panels,
                    const int8_t* b_panels, const int32_t* bias, int8_t* c,
                    int c_stride, bool to_panels) {
  const int chunks = (depth + kTile - 1) / kTile;
#ifdef BERT_PROFILE
  matrix_macs += uint64_t(rows) * cols * depth;
#endif
  // Bit 16: columns 64..127 of a tile go to the next 4 KB output panel.
  cfu_op6(2, depth | (to_panels ? 1 << 16 : 0), to_panels ? kTile : c_stride);
  cfu_op6(3, Pair(p.input_offset, p.weights_offset), p.output_multiplier);
  cfu_op6(4, Pair(p.output_shift, p.output_offset),
          Pair(p.quantized_activation_min, p.quantized_activation_max));
  for (int m = 0; m < rows; m += kTile) {
    for (int n = 0; n < cols; n += kWeightTile) {
      cfu_op6(0, a_panels + (m / kTile) * chunks * kPanel,
              b_panels + (n / kWeightTile) * chunks * kWeightPanel);
      int8_t* dst = to_panels
                        ? output_panels +
                              ((m / kTile) * (cols / kTile) + n / kTile) * kPanel
                        : c + m * c_stride + n;
      cfu_op6(1, dst, bias ? bias + n : nullptr);
      Check(cfu_op6(10, std::min(kTile, rows - m),
                    std::min(kWeightTile, cols - n)));
      Trace('.');
      ++tiles;
    }
  }
}

// Activations of the last packing, for ReusePackedInput().
BERT_ZEROED const int8_t* packed_source;
BERT_ZEROED int packed_rows, packed_depth, packed_offset;
BERT_ZEROED bool packed_reuse_allowed;
BERT_ZEROED bool cpu_wrote_panels;

// Lays `rows` x `depth` activations out in activation_panels. With whole
// 64-byte chunks the NPU's row copy does it (one command per chunk of a 64-row
// tile); otherwise the CPU does, padding the last chunk.
void PackActivations(const int8_t* a, int rows, int depth, int32_t offset) {
  if (packed_reuse_allowed && packed_source == a && packed_rows >= rows &&
      packed_depth == depth && packed_offset == offset) {
    packed_reuse_allowed = false;
    return;  // already there (same input as the previous FULLY_CONNECTED)
  }
  packed_reuse_allowed = false;
  packed_source = nullptr;
  const int chunks = (depth + kTile - 1) / kTile;
  if (depth % kTile == 0 && depth <= 65535) {
    // The CPU's dirty lines must reach memory before the DMA reads them; if the
    // CPU ever wrote the panels itself, drop those lines from its cache too.
    PrepareDma(activation_panels, cpu_wrote_panels
                                      ? size_t((rows + kTile - 1) / kTile) *
                                            chunks * kPanel
                                      : 0);
    cpu_wrote_panels = false;
    for (int m = 0; m < rows; m += kTile) {
      const int tile_rows = rows - m < kTile ? rows - m : kTile;
      for (int k = 0; k < chunks; ++k) {
        cfu_op6(0, a + m * depth + k * kTile,
                activation_panels + ((m / kTile) * chunks + k) * kPanel);
        Check(cfu_op6(6, tile_rows, depth));
      }
    }
  } else {
    PackPanels(a, rows, depth, int8_t(-offset), kTile, activation_panels);
    cpu_wrote_panels = true;
  }
  packed_source = a;
  packed_rows = rows;
  packed_depth = depth;
  packed_offset = offset;
}

bool CanPack(const PackedWeights* packed, const tflite::FullyConnectedParams& p,
             int rows, int depth) {
  const int chunks = (depth + kTile - 1) / kTile;
  return packed != nullptr &&
         ((rows + kTile - 1) / kTile) * chunks <= kMaxActivationPanels &&
         p.input_offset >= -127 && p.input_offset <= 128;
}
}  // namespace

void ReusePackedInput() { packed_reuse_allowed = true; }

bool MatrixToPanels(const tflite::FullyConnectedParams& p, int rows, int cols,
                    int depth, const int8_t* a, const int8_t* b,
                    const int32_t* bias, const int8_t* tensor) {
  const uint64_t start = perf_get_mcycle64();
  const PackedWeights* packed = FindPacked(b, cols, depth);
  if (!CanPack(packed, p, rows, depth) || cols % kTile != 0 ||
      ((rows + kTile - 1) / kTile) * (cols / kTile) > kMaxActivationPanels) {
    return false;
  }
  Trace('O');
  PackActivations(a, rows, depth, p.input_offset);
  pack_cycles += perf_get_mcycle64() - start;
  // The CPU never touches output_panels, so only its dirty data needs care.
  PrepareDma(output_panels, 0);
  RunPackedTiles(p, rows, cols, depth, activation_panels, packed->panels, bias,
                 nullptr,
                 0, true);
  panel_tensor = tensor;
  panel_rows = rows;
  panel_cols = cols;
  matrix_cycles += perf_get_mcycle64() - start;
  Trace('o');
  return true;
}

void Matrix(const tflite::FullyConnectedParams& p, int rows, int cols, int depth,
            const int8_t* a, const int8_t* b, const int32_t* bias, int8_t* c,
            int c_stride) {
  const uint64_t start = perf_get_mcycle64();
  const PackedWeights* packed = FindPacked(b, cols, depth);
  // Input that MatrixToPanels left in output_panels instead of in memory.
  const bool in_panels = panel_tensor != nullptr && panel_tensor == a &&
                         panel_rows >= rows && panel_cols == depth;
  panel_tensor = nullptr;
  if (in_panels && !CanPack(packed, p, rows, depth)) {
    // Not expected (the consumer is always packed): rebuild the tensor.
    int8_t* tensor = const_cast<int8_t*>(a);
    for (int r = 0; r < rows; ++r) {
      for (int k = 0; k < depth / kTile; ++k) {
        memcpy(tensor + r * depth + k * kTile,
               output_panels + ((r / kTile) * (depth / kTile) + k) * kPanel +
                   (r % kTile) * kTile,
               kTile);
      }
    }
  }
  if (CanPack(packed, p, rows, depth)) {
    Trace('P');
    const int8_t* a_panels = output_panels;
    if (!in_panels) {
      PackActivations(a, rows, depth, p.input_offset);
      a_panels = activation_panels;
    }
    pack_cycles += perf_get_mcycle64() - start;
    Trace('f');
    PrepareDma(c, size_t(rows - 1) * c_stride + cols);
    Trace('x');
    RunPackedTiles(p, rows, cols, depth, a_panels, packed->panels, bias, c,
                   c_stride, false);
    matrix_cycles += perf_get_mcycle64() - start;
    Trace('p');
    return;
  }
  // Operands 64 bytes deep are already in panel order (Q.K^T): no packing.
  if (depth == kTile && ((reinterpret_cast<uintptr_t>(a) |
                          reinterpret_cast<uintptr_t>(b)) & 3) == 0) {
    PrepareDma(c, size_t(rows - 1) * c_stride + cols);
    RunPackedTiles(p, rows, cols, depth, a, b, bias, c, c_stride, false);
    matrix_cycles += perf_get_mcycle64() - start;
    return;
  }
#ifdef BERT_PROFILE
  matrix_macs += uint64_t(rows) * cols * depth;
#endif
  Trace('L');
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

bool MapEnabled() {
#if defined(BERT_NO_MAP)
  return false;
#else
  return Enabled();
#endif
}

void MapBegin(const MapOp& op, int8_t* output, size_t bytes) {
  Trace('M');
  map_start = perf_get_mcycle64();
  ++map_ops;
  // Also writes back the tables and inputs the CPU has just produced.
  PrepareDma(output, bytes);
  cfu_op6(3, Pair(op.a_offset, op.b_offset), op.multiplier);
  cfu_op6(4, Pair(op.shift, op.out_offset), Pair(op.min, op.max));
  if (op.mode != 1) {
    cfu_op6(7, 4, 0);  // any valid count: table loads are always 256 words
    Check(cfu_op6(8, op.table_a, 0));
    Check(cfu_op6(8, op.table_b, 1));
  }
  Trace('b');
  // The mode travels with every MapSetup.
  map_mode = op.mode;
}

void MapSetup(int count, const int8_t* b_constant) {
  uint32_t word = uint32_t(count) | (uint32_t(map_mode) << 16);
  if (b_constant) word |= (1u << 18) | (uint32_t(uint8_t(*b_constant)) << 24);
  cfu_op6(7, word, 0);
}

void MapLoadB(const int8_t* b) { Check(cfu_op6(8, b, 2)); }
void MapRun(const int8_t* a, int8_t* out) { Check(cfu_op6(9, a, out)); }
int32_t MapSum() { return int32_t(cfu_op6(11, 0, 0)); }
void MapEnd() {
  Trace('e'); map_cycles += perf_get_mcycle64() - map_start; }

BERT_ZEROED uint64_t copy_cycles, copy_bytes;

bool CopyBytes(void* dst, const void* src, size_t bytes) {
  // The NPU's row copy moves 64-byte rows; worth it for large blocks only.
  if (!Enabled() || bytes < 4096 || bytes % 64 != 0 || bytes / 64 > 65535) {
    return false;
  }
  const uint64_t start = perf_get_mcycle64();
  PrepareDma(dst, bytes);
  cfu_op6(0, src, dst);
  Check(cfu_op6(6, bytes / 64, 64));
  copy_bytes += bytes;
  copy_cycles += perf_get_mcycle64() - start;
  return true;
}

BERT_ZEROED uint64_t cpu_transpose_cycles;
void RecordCpuTranspose(uint64_t cycles) { cpu_transpose_cycles += cycles; }

bool TransposeHeads(int outer, int middle, int inner, int bytes,
                    const int8_t* src, int8_t* dst) {
  if (!Enabled() || bytes != 64 || middle < 1 || inner < 1 || middle > 65535) {
    return false;
  }
  Trace('T');
  InvalidateRowSums();
  // Q and K of a constant-attention layer are never read.
  if (PlanScoresDead() || PlanValueDead()) return true;
  const uint64_t start = perf_get_mcycle64();
  // [heads, tokens] -> [tokens, heads] of an attention result of which only
  // token 0 is read.
  const int needed = outer == 1 && PlanOneRow(inner) ? 1 : inner;
  PrepareDma(dst, size_t(outer) * middle * needed * bytes);
  for (int batch = 0; batch < outer; ++batch) {
    for (int i = 0; i < needed; ++i) {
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
#ifdef BERT_PROFILE
void PrintMatrixWork(unsigned sample) {
  printf("MATRIX_WORK,%u,", sample);
  perf_print_cycles(matrix_macs);
  printf(",%u,%u\n", tiles, map_ops);
}
#endif

void ResetMetrics() {
#ifdef BERT_PROFILE
  matrix_macs = 0;
#endif
  fc_calls = bmm_calls = transpose_calls = tiles = map_ops = 0;
  matrix_cycles = transpose_cycles = map_cycles = pack_cycles = 0;
  dma_prep_cycles = 0;
  copy_cycles = copy_bytes = cpu_transpose_cycles = 0;
  dma_prep_calls = 0;
}
void PrintMetrics() {
  printf("NPU FC=%u BMM=%u transpose=%u matrix tiles=%u\n", fc_calls, bmm_calls,
         transpose_calls, tiles);
  printf("Matrix driver cycles: "); perf_print_cycles(matrix_cycles);
  printf(" (activation packing: "); perf_print_cycles(pack_cycles);
  printf(")\nHead transpose cycles: "); perf_print_cycles(transpose_cycles);
  printf("\nElement-wise engine ops=%u cycles: ", map_ops); perf_print_cycles(map_cycles);
  printf("\nNPU copies (RESHAPE): bytes="); perf_print_cycles(copy_bytes);
  printf(" cycles: "); perf_print_cycles(copy_cycles);
  printf("\nCPU operand transposes (BATCH_MATMUL) cycles: ");
  perf_print_cycles(cpu_transpose_cycles);
  printf("\nCache maintenance for DMA: calls=%u cycles: ", dma_prep_calls);
  perf_print_cycles(dma_prep_cycles);
  putchar('\n');
}
}  // namespace bert
