#include "npu_selftest.h"

#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "bert_accel.h"
#include "bert_ops.h"
#include "tensorflow/lite/kernels/internal/reference/integer_ops/add.h"
#include "tensorflow/lite/kernels/internal/reference/integer_ops/mul.h"
#include "cfu.h"
#include "perf.h"
#include "tensorflow/lite/kernels/internal/common.h"

namespace {
const int kPanel = 4096;
const int kMaxChunks = 32;
alignas(4096) int8_t a_panels[kMaxChunks * kPanel];
alignas(4096) int8_t b_panels[kMaxChunks * 2 * kPanel];  // 128 rows each
alignas(64) int8_t plain_a[64 * 256], plain_b[64 * 256];
alignas(64) int8_t result[64 * 140], expected[64 * 140];
alignas(64) int32_t bias[128];
alignas(64) int32_t table_a[256], table_b[256];
alignas(64) int8_t map_a[1024], map_b[1024], map_out[1024 + 8], map_ref[1024];

uint32_t rng = 12345;
uint32_t Rand() {
  rng ^= rng << 13;
  rng ^= rng >> 17;
  rng ^= rng << 5;
  return rng;
}
void Fill(int8_t* data, int bytes) {
  for (int i = 0; i < bytes; ++i) data[i] = int8_t(Rand());
}
uint32_t Pair(int low, int high) {
  return (uint32_t(high) << 16) | (uint32_t(low) & 0xffff);
}

struct Quant {
  int32_t a_offset, b_offset, multiplier;
  int shift;
  int32_t out_offset, min, max;
};
const Quant kQuant = {5, -3, 1518500250, -9, 7, -128, 127};

int8_t Requant(int32_t value, const Quant& q) {
  int32_t out =
      tflite::MultiplyByQuantizedMultiplier(value, q.multiplier, q.shift) +
      q.out_offset;
  if (out < q.min) out = q.min;
  if (out > q.max) out = q.max;
  return int8_t(out);
}
void Configure(const Quant& q) {
  cfu_op6(3, Pair(q.a_offset, q.b_offset), q.multiplier);
  cfu_op6(4, Pair(q.shift, q.out_offset), Pair(q.min, q.max));
}

BERT_ZEROED int failures;
void Report(const char* what, const int8_t* got, const int8_t* want, int bytes,
            uint32_t status, uint64_t cycles) {
  int bad = 0;
  for (int i = 0; i < bytes; ++i) bad += got[i] != want[i];
  const bool ok = bad == 0 && status == 0;
  if (!ok) ++failures;
  printf(" -> %s status=%u mismatches=%d cycles=", ok ? "PASS" : "FAIL",
         unsigned(status), bad);
  perf_print_cycles(cycles);
  printf("  (%s)\n", what);
}

void MatrixCase(bool packed, int rows, int cols, int depth, bool with_bias) {
  const Quant& q = kQuant;
  const int chunks = (depth + 63) / 64;
  const int stride = cols + 3;
  printf("[matrix %s] rows=%d cols=%d depth=%d bias=%d ...",
         packed ? "packed" : "legacy", rows, cols, depth, int(with_bias));
  fflush(stdout);
  const int8_t pad_a = int8_t(-q.a_offset), pad_b = int8_t(-q.b_offset);
  if (packed) {
    memset(a_panels, pad_a, chunks * kPanel);
    memset(b_panels, pad_b, chunks * 2 * kPanel);
    for (int k = 0; k < chunks; ++k) {
      const int bytes = depth - 64 * k < 64 ? depth - 64 * k : 64;
      for (int r = 0; r < rows; ++r) Fill(a_panels + k * kPanel + r * 64, bytes);
      for (int r = 0; r < cols; ++r) Fill(b_panels + k * 2 * kPanel + r * 64, bytes);
    }
  } else {
    Fill(plain_a, rows * depth);
    Fill(plain_b, cols * depth);
  }
  for (int n = 0; n < cols; ++n) bias[n] = int32_t(Rand()) >> 12;
  memset(result, 0x55, sizeof(result));
  memset(expected, 0x55, sizeof(expected));
  for (int m = 0; m < rows; ++m) {
    for (int n = 0; n < cols; ++n) {
      int32_t acc = with_bias ? bias[n] : 0;
      for (int k = 0; k < depth; ++k) {
        const int a = packed ? a_panels[(k / 64) * kPanel + m * 64 + k % 64]
                             : plain_a[m * depth + k];
        const int b = packed ? b_panels[(k / 64) * 2 * kPanel + n * 64 + k % 64]
                             : plain_b[n * depth + k];
        acc += (a + q.a_offset) * (b + q.b_offset);
      }
      expected[m * stride + n] = Requant(acc, q);
    }
  }
  bert::FlushForDma(result, sizeof(result));
  const uint64_t start = perf_get_mcycle64();
  cfu_op6(2, depth, stride);
  Configure(q);
  if (packed) cfu_op6(0, a_panels, b_panels);
  else cfu_op6(0, plain_a, plain_b);
  cfu_op6(1, result, with_bias ? bias : nullptr);
  const uint32_t status =
      packed ? cfu_op6(10, rows, cols) : cfu_op6(5, rows, cols);
  const uint64_t cycles = perf_get_mcycle64() - start;
  Report("matrix", result, expected, sizeof(result), status, cycles);
}

void MapCase(int mode, int count, int b_kind) {  // b_kind 0 block, 1 constant
  const Quant q = {mode == 1 ? 9 : 0, mode == 1 ? -4 : 0, 1518500250,
                   mode == 0 ? -17 : mode == 1 ? -6 : -14, -11, -128, 127};
  printf("[map mode=%d count=%d %s] ...", mode, count,
         b_kind ? "constant" : "block");
  fflush(stdout);
  Fill(map_a, 1024);
  Fill(map_b, 1024);
  const int8_t constant = int8_t(Rand());
  const int range = mode == 2 ? 16000 : (1 << 26);
  for (int i = 0; i < 256; ++i) {
    table_a[i] = int32_t(Rand() % (2 * range)) - range;
    table_b[i] = int32_t(Rand() % (2 * range)) - range;
  }
  memset(map_out, 0x33, sizeof(map_out));
  int32_t sum = 0;
  for (int i = 0; i < count; ++i) {
    const int a = map_a[i], b = b_kind ? constant : map_b[i];
    int32_t v;
    if (mode == 0) v = table_a[uint8_t(a)] + table_b[uint8_t(b)];
    else if (mode == 1) v = (a + q.a_offset) * (b + q.b_offset);
    else {
      const int32_t d = table_a[uint8_t(a)] - table_b[uint8_t(b)];
      v = int32_t(uint32_t(d) * uint32_t(d));
    }
    map_ref[i] = Requant(v, q);
    sum += map_ref[i];
  }
  bert::FlushForDma(map_out, sizeof(map_out));
  const uint64_t start = perf_get_mcycle64();
  Configure(q);
  uint32_t status = 0;
  cfu_op6(7, 4, 0);
  status |= cfu_op6(8, table_a, 0);
  status |= cfu_op6(8, table_b, 1);
  cfu_op6(7, uint32_t(count) | (uint32_t(mode) << 16) |
                 (b_kind ? (1u << 18) | (uint32_t(uint8_t(constant)) << 24) : 0),
          0);
  if (!b_kind) status |= cfu_op6(8, map_b, 2);
  status |= cfu_op6(9, map_a, map_out);
  const int32_t reported = int32_t(cfu_op6(11, 0, 0));
  const uint64_t cycles = perf_get_mcycle64() - start;
  if (reported != sum) status |= 0x100;
  // Bytes after `count` must be untouched.
  for (int i = count; i < int(sizeof(map_out)); ++i) {
    if (map_out[i] != 0x33) status |= 0x200;
  }
  Report("map", map_out, map_ref, count, status, cycles);
}

// ---- whole kernels: the driver paths the inference uses --------------------
const int kRows = 125, kCols = 512;
alignas(64) int8_t t_a[kRows * kCols], t_b[kRows * kCols], t_out[kRows * kCols],
    t_ref[kRows * kCols];
alignas(64) int8_t t_rows[kRows], t_vector[kCols], t_mean[kRows], t_mean_ref[kRows];
alignas(64) int8_t fc_w[kCols * 2048], fc_out[kRows * kCols], fc_ref[kRows * kCols];
alignas(64) int8_t fc_in[kRows * 2048];
alignas(64) int32_t fc_bias[kCols];

tflite::RuntimeShape Shape(int a, int b, int c) {
  const int32_t dims[3] = {a, b, c};
  return tflite::RuntimeShape(3, dims);
}

void KernelReport(const char* what, const int8_t* got, const int8_t* want,
                  int bytes, bool handled, uint64_t cycles) {
  int bad = 0;
  for (int i = 0; i < bytes; ++i) bad += got[i] != want[i];
  const bool ok = bad == 0 && handled;
  if (!ok) ++failures;
  printf(" -> %s handled=%d mismatches=%d cycles=", ok ? "PASS" : "FAIL",
         int(handled), bad);
  perf_print_cycles(cycles);
  printf("  (%s)\n", what);
}

void AddCase(int kind) {  // 0 full+full, 1 vector+full, 2 full+row scalar
  tflite::ArithmeticParams p = {};
  p.left_shift = 20;
  p.input1_offset = 12; p.input2_offset = -7; p.output_offset = -3;
  p.input1_multiplier = 1073741824; p.input1_shift = 0;
  p.input2_multiplier = 1648172134; p.input2_shift = -2;
  p.output_multiplier = 1401298312; p.output_shift = -18;
  p.quantized_activation_min = -128; p.quantized_activation_max = 127;
  printf("[kernel ADD kind=%d] ...", kind);
  fflush(stdout);
  Fill(t_a, sizeof(t_a)); Fill(t_b, sizeof(t_b));
  Fill(t_rows, sizeof(t_rows)); Fill(t_vector, sizeof(t_vector));
  const tflite::RuntimeShape full = Shape(1, kRows, kCols);
  const tflite::RuntimeShape rows = Shape(1, kRows, 1);
  const tflite::RuntimeShape vector = Shape(1, 1, kCols);
  const tflite::RuntimeShape& s1 = kind == 1 ? vector : full;
  const tflite::RuntimeShape& s2 = kind == 2 ? rows : full;
  const int8_t* in1 = kind == 1 ? t_vector : t_a;
  const int8_t* in2 = kind == 2 ? t_rows : t_b;
  tflite::reference_integer_ops::BroadcastAdd4DSlow(p, s1, in1, s2, in2, full, t_ref);
  const uint64_t start = perf_get_mcycle64();
  const bool handled = bert::FastAdd(p, s1, in1, s2, in2, full, t_out);
  const uint64_t cycles = perf_get_mcycle64() - start;
  KernelReport("ADD", t_out, t_ref, sizeof(t_out), handled, cycles);
  if (kind == 0) {
    // MEAN straight after: uses the row sums the NPU reported.
    printf("[kernel MEAN after ADD] ...");
    fflush(stdout);
    for (int r = 0; r < kRows; ++r) {
      int32_t sum = 0;
      for (int c = 0; c < kCols; ++c) sum += t_ref[r * kCols + c];
      t_mean_ref[r] = int8_t(sum / kCols);
    }
    const int dims[3] = {1, kRows, kCols};
    const int axis[1] = {2};
    const uint64_t mean_start = perf_get_mcycle64();
    const bool mean_handled =
        bert::FastMean(t_out, dims, 3, axis, 1, 0, 1.0f, 0, 1.0f, t_mean);
    KernelReport("MEAN", t_mean, t_mean_ref, kRows, mean_handled,
                 perf_get_mcycle64() - mean_start);
  }
}

void MulCase(int kind) {  // 0 full*full, 1 row scalar*full, 2 row scalar*vector
  tflite::ArithmeticParams p = {};
  p.input1_offset = 5; p.input2_offset = -9; p.output_offset = 4;
  p.output_multiplier = 1340000000; p.output_shift = -7;
  p.quantized_activation_min = -128; p.quantized_activation_max = 127;
  printf("[kernel MUL kind=%d] ...", kind);
  fflush(stdout);
  Fill(t_a, sizeof(t_a)); Fill(t_b, sizeof(t_b));
  Fill(t_rows, sizeof(t_rows)); Fill(t_vector, sizeof(t_vector));
  const tflite::RuntimeShape full = Shape(1, kRows, kCols);
  const tflite::RuntimeShape rows = Shape(1, kRows, 1);
  const tflite::RuntimeShape vector = Shape(1, 1, kCols);
  const tflite::RuntimeShape& s1 = kind == 0 ? full : rows;
  const tflite::RuntimeShape& s2 = kind == 2 ? vector : full;
  const int8_t* in1 = kind == 0 ? t_a : t_rows;
  const int8_t* in2 = kind == 2 ? t_vector : t_b;
  tflite::reference_integer_ops::BroadcastMul4DSlow(p, s1, in1, s2, in2, full, t_ref);
  const uint64_t start = perf_get_mcycle64();
  const bool handled = bert::FastMul(p, s1, in1, s2, in2, full, t_out);
  KernelReport("MUL", t_out, t_ref, sizeof(t_out), handled,
               perf_get_mcycle64() - start);
}

void FullyConnectedCase(int rows, int depth) {
  tflite::FullyConnectedParams p = {};
  p.input_offset = 9; p.weights_offset = 0; p.output_offset = -5;
  p.output_multiplier = 1200000000; p.output_shift = -9;
  p.quantized_activation_min = -128; p.quantized_activation_max = 127;
  printf("[kernel FC rows=%d depth=%d packed] ...", rows, depth);
  fflush(stdout);
  Fill(fc_in, rows * depth);
  Fill(fc_w, kCols * depth);
  for (int n = 0; n < kCols; ++n) fc_bias[n] = int32_t(Rand()) >> 10;
  for (int m = 0; m < rows; ++m) {
    for (int n = 0; n < kCols; ++n) {
      int32_t acc = fc_bias[n];
      for (int k = 0; k < depth; ++k) {
        acc += (fc_in[m * depth + k] + p.input_offset) * fc_w[n * depth + k];
      }
      int32_t out = tflite::MultiplyByQuantizedMultiplier(
                        acc, p.output_multiplier, p.output_shift) + p.output_offset;
      fc_ref[m * kCols + n] = int8_t(out < -128 ? -128 : out > 127 ? 127 : out);
    }
  }
  bert::PackWeights(fc_w, kCols, depth, p.weights_offset);
  const uint64_t start = perf_get_mcycle64();
  bert::Matrix(p, rows, kCols, depth, fc_in, fc_w, fc_bias, fc_out, kCols);
  KernelReport("FC", fc_out, fc_ref, rows * kCols, true,
               perf_get_mcycle64() - start);
}
}  // namespace

void npu_selftest(void) {
  printf("\n=== NPU self-test ===\n");
  failures = 0;
  rng = 12345;
  MatrixCase(false, 16, 16, 64, true);
  MatrixCase(false, 64, 64, 200, false);
  MatrixCase(true, 4, 4, 64, false);
  MatrixCase(true, 64, 64, 64, true);
  MatrixCase(true, 61, 64, 128, true);
  MatrixCase(true, 64, 64, 512, true);
  MatrixCase(true, 1, 64, 2048, false);
  MatrixCase(true, 64, 2, 2048, true);
  MatrixCase(true, 64, 64, 2048, true);
  MatrixCase(true, 64, 128, 512, true);
  MatrixCase(true, 61, 125, 64, false);
  MatrixCase(true, 64, 128, 2048, true);
  MatrixCase(true, 7, 33, 130, false);
  for (int mode = 0; mode < 3; ++mode) {
    MapCase(mode, 512, 0);
    MapCase(mode, 1024, 1);
    MapCase(mode, 1021, 0);
    MapCase(mode, 3, 1);
  }
  for (int kind = 0; kind < 3; ++kind) AddCase(kind);
  for (int kind = 0; kind < 3; ++kind) MulCase(kind);
  FullyConnectedCase(4, 512);
  FullyConnectedCase(125, 2048);
  printf("NPU self-test: %s (%d failing cases)\n",
         failures ? "FAIL" : "ALL PASS", failures);
}
