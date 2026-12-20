// Host-side randomized bit-exactness test: bert_ops fast paths vs TFLM reference.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>

#include "bert_accel.h"
#include "bert_ops.h"
#include "tensorflow/lite/kernels/internal/common.h"
#include "tensorflow/lite/kernels/internal/quantization_util.h"
#include "tensorflow/lite/kernels/internal/reference/integer_ops/add.h"
#include "tensorflow/lite/kernels/internal/reference/integer_ops/mul.h"
#include "tensorflow/lite/kernels/internal/reference/reduce.h"
#include "tensorflow/lite/kernels/internal/reference/softmax.h"
#include "tensorflow/lite/kernels/internal/reference/sub.h"

using namespace tflite;

// The plan (bert_plan.cc) is inert on the host: no NPU.
namespace bert {
bool Enabled() { return false; }
void Matrix(const tflite::FullyConnectedParams&, int, int, int, const int8_t*,
            const int8_t*, const int32_t*, int8_t*, int) {}
void Trace(char) {}
bool MatrixToPanels(const tflite::FullyConnectedParams&, int, int, int,
                    const int8_t*, const int8_t*, const int32_t*, const int8_t*) {
  return false;
}
void ReusePackedInput() {}
bool CopyBytes(void*, const void*, size_t) { return false; }
void RecordCpuTranspose(uint64_t) {}
bool MapEnabled() { return false; }
void MapBegin(const MapOp&, int8_t*, size_t) {}
void MapSetup(int, const int8_t*) {}
void MapLoadB(const int8_t*) {}
void MapRun(const int8_t*, int8_t*) {}
int32_t MapSum() { return 0; }
void MapEnd() {}
}  // namespace bert

static uint64_t rng_state = 88172645463325252ull;
static uint32_t Rand() {
  rng_state ^= rng_state << 13; rng_state ^= rng_state >> 7; rng_state ^= rng_state << 17;
  return uint32_t(rng_state >> 16);
}
static int Range(int lo, int hi) { return lo + int(Rand() % uint32_t(hi - lo + 1)); }

// Copy of SquaredDifference() from micro/kernels/squared_difference.cc.
static int8_t SquaredDifference(int8_t x, int8_t y, const ArithmeticParams& params) {
  const int32_t input1_val = params.input1_offset + x;
  const int32_t input2_val = params.input2_offset + y;
  const int32_t shifted_input1_val = input1_val * (1 << params.left_shift);
  const int32_t shifted_input2_val = input2_val * (1 << params.left_shift);
  const int32_t scaled_input1_val = MultiplyByQuantizedMultiplierSmallerThanOneExp(
      shifted_input1_val, params.input1_multiplier, params.input1_shift);
  const int32_t scaled_input2_val = MultiplyByQuantizedMultiplierSmallerThanOneExp(
      shifted_input2_val, params.input2_multiplier, params.input2_shift);
  const int32_t raw_diff = scaled_input1_val - scaled_input2_val;
  const int32_t squared_raw_diff = raw_diff * raw_diff;
  const int32_t raw_output = MultiplyByQuantizedMultiplierSmallerThanOneExp(
      squared_raw_diff, params.output_multiplier, params.output_shift) + params.output_offset;
  const int32_t clamped_output = std::min(params.quantized_activation_max,
      std::max(params.quantized_activation_min, raw_output));
  return static_cast<int8_t>(clamped_output);
}

static void Fill(std::vector<int8_t>& v, int mode) {
  // mode 0: uniform, 1: narrow around a centre, 2: extremes
  int centre = Range(-128, 127);
  for (auto& x : v) {
    if (mode == 0) x = int8_t(Range(-128, 127));
    else if (mode == 1) { int t = centre + Range(-6, 6); x = int8_t(t < -128 ? -128 : t > 127 ? 127 : t); }
    else x = (Rand() & 1) ? 127 : -128;
  }
}

static int failures, handled, skipped;

static RuntimeShape S(std::initializer_list<int> dims) {
  std::vector<int32_t> v(dims);
  return RuntimeShape(int(v.size()), v.data());
}

static void Set(RuntimeShape* dst, const RuntimeShape& src) {
  dst->ReplaceWith(src.DimensionsCount(), src.DimsData());
}

static void Shapes(int kind, int rows, int cols, RuntimeShape* s1, RuntimeShape* s2, RuntimeShape* so) {
  const RuntimeShape full = S({1, rows, cols}), full2 = S({rows, cols}), scalar, one = S({1}),
      rowsc = S({rows, 1}), rowsc3 = S({1, rows, 1}), colv = S({cols}), colv4 = S({1, 1, 1, cols});
  Set(so, full);
  switch (kind) {
    case 0: Set(s1, full); Set(s2, full); break;
    case 1: Set(s1, full2); Set(s2, full); break;
    case 2: Set(s1, full); Set(s2, scalar); break;
    case 3: Set(s1, one); Set(s2, full); break;
    case 4: Set(s1, rowsc); Set(s2, full); break;
    case 5: Set(s1, full); Set(s2, rowsc3); break;
    case 6: Set(s1, colv); Set(s2, full); break;
    case 7: Set(s1, full); Set(s2, colv); break;
    case 8: Set(s1, rowsc); Set(s2, colv); break;
    case 9: Set(s1, colv); Set(s2, rowsc3); break;
    case 10: Set(s1, S({1, 2, rows / 2 ? rows / 2 : 1, cols})); Set(s2, colv4);
             Set(so, *s1); break;
    default: Set(s1, rowsc3); Set(s2, scalar); Set(so, rowsc3); break;
  }
}

static void TestBinary(int op, int iterations) {
  static const char* names[] = {"ADD", "SUB", "MUL", "SQDIFF"};
  for (int it = 0; it < iterations; ++it) {
    int rows = Range(1, 40) * (Rand() % 4 == 0 ? 8 : 1), cols = Range(1, 300);
    if (Rand() % 8 == 0) { rows = 125; cols = 512; }
    RuntimeShape s1, s2, so;
    Shapes(Range(0, 11), rows, cols, &s1, &s2, &so);
    std::vector<int8_t> a(s1.FlatSize()), b(s2.FlatSize()), fast(so.FlatSize(), 77), ref(so.FlatSize(), 78);
    Fill(a, Range(0, 2)); Fill(b, Range(0, 2));
    // Repeated rows (and repeated per-row scalars) exercise the row reuse paths.
    if (Rand() % 2 == 0) {
      const int out_rows = so.FlatSize() / cols;
      for (auto* v : {&a, &b}) {
        if (int(v->size()) == out_rows * cols && cols > 1) {
          for (int r = 1; r < out_rows; ++r) {
            if (Rand() % 2) memcpy(v->data() + r * cols, v->data() + Range(0, r - 1) * cols, cols);
          }
        } else if (int(v->size()) == out_rows) {
          for (int r = 1; r < out_rows; ++r) if (Rand() % 2) (*v)[r] = (*v)[Range(0, r - 1)];
        }
      }
    }
    ArithmeticParams p = {};
    p.input1_offset = Range(-127, 128); p.input2_offset = Range(-127, 128);
    p.output_offset = Range(-128, 127);
    p.quantized_activation_min = -128; p.quantized_activation_max = 127;
    if (Rand() % 6 == 0) { p.quantized_activation_min = Range(-128, 0); p.quantized_activation_max = Range(0, 127); }
    auto mult = [] { uint32_t r = Rand() % 6; return r == 0 ? int32_t(1 << 30) : r == 1 ? int32_t(0x7fffffff) : Range(1 << 30, 0x7fffffff); };
    p.input1_multiplier = mult(); p.input2_multiplier = mult(); p.output_multiplier = mult();
    if (op == 2) {
      p.output_shift = Range(-14, 3);
    } else if (op == 3) {
      p.left_shift = 7; p.input1_shift = Range(-3, 0); p.input2_shift = Range(-3, 0); p.output_shift = Range(-22, -8);
    } else {
      p.left_shift = 20; p.input1_shift = Range(-4, 0); p.input2_shift = Range(-4, 0); p.output_shift = Range(-21, -15);
    }
    bool ok = false;
    switch (op) {
      case 0:
        ok = bert::FastAdd(p, s1, a.data(), s2, b.data(), so, fast.data());
        reference_integer_ops::BroadcastAdd4DSlow(p, s1, a.data(), s2, b.data(), so, ref.data());
        break;
      case 1:
        ok = bert::FastSub(p, s1, a.data(), s2, b.data(), so, fast.data());
        reference_ops::BroadcastQuantSubSlow(p, s1, a.data(), s2, b.data(), so, ref.data());
        break;
      case 2:
        ok = bert::FastMul(p, s1, a.data(), s2, b.data(), so, fast.data());
        reference_integer_ops::BroadcastMul4DSlow(p, s1, a.data(), s2, b.data(), so, ref.data());
        break;
      case 3:
        ok = bert::FastSquaredDifference(p, s1, a.data(), s2, b.data(), so, fast.data());
        reference_integer_ops::BroadcastBinaryFunction4DSlow(
            p, s1, a.data(), s2, b.data(), so, ref.data(),
            reference_integer_ops::CheckArithmeticParams, SquaredDifference);
        break;
    }
    if (!ok) { ++skipped; continue; }
    ++handled;
    if (memcmp(fast.data(), ref.data(), fast.size()) != 0) {
      if (++failures < 10) printf("FAIL %s it=%d rows=%d cols=%d\n", names[op], it, rows, cols);
    }
  }
}

static void TestMean(int iterations) {
  for (int it = 0; it < iterations; ++it) {
    int rows = Range(1, 130), cols = Range(1, 600);
    int dims[3] = {1, rows, cols}, out_dims[3] = {1, rows, 1};
    int axis[1] = {Rand() & 1 ? 2 : -1};
    std::vector<int8_t> in(rows * cols), fast(rows, 1), ref(rows, 2);
    Fill(in, Range(0, 2));
    const bool same = Rand() % 3 == 0;
    const int32_t izp = Range(-128, 127), ozp = same ? izp : Range(-128, 127);
    const float iscale = 0.001f * Range(1, 4000), oscale = same ? iscale : 0.001f * Range(1, 4000);
    int temp_index[5], resolved_axis[2];
    std::vector<int32_t> temp_sum(rows);
    if (Rand() % 2) bert::PrepareMean(izp, iscale, ozp, oscale, cols);  // table path
    if (!bert::FastMean(in.data(), dims, 3, axis, 1, izp, iscale, ozp, oscale, fast.data())) { ++skipped; continue; }
    ++handled;
    if (same) {
      reference_ops::Mean<int8_t, int32_t>(in.data(), dims, 3, ref.data(), out_dims, 3, axis, 1, true,
                                           temp_index, resolved_axis, temp_sum.data());
    } else {
      reference_ops::QuantizedMeanOrSumExtraArgs<int8_t, int32_t>(
          in.data(), izp, iscale, dims, 3, ref.data(), oscale, 0, 0, ozp, out_dims, 3, axis, 1, true,
          temp_index, resolved_axis, temp_sum.data(), false);
    }
    if (memcmp(fast.data(), ref.data(), rows) != 0 && ++failures < 10) printf("FAIL MEAN it=%d\n", it);
  }
}

// Every possible row sum: rows built to hit chosen sums, table path vs reference.
static void TestMeanSums(int iterations) {
  for (int it = 0; it < iterations; ++it) {
    const int cols = Range(1, 3) == 1 ? 512 : Range(1, 600);
    const int rows = 128;
    const bool same = false;
    const int32_t izp = Range(-128, 127), ozp = Range(-128, 127);
    const float iscale = 0.0005f * Range(1, 8000), oscale = 0.0005f * Range(1, 8000);
    (void)same;
    bert::PrepareMean(izp, iscale, ozp, oscale, cols);
    int dims[3] = {1, rows, cols}, out_dims[3] = {1, rows, 1};
    int axis[1] = {2};
    std::vector<int8_t> in(rows * cols), fast(rows), ref(rows);
    for (int r = 0; r < rows; ++r) {
      // A sum spread over the whole range, then realised with valid bytes.
      int32_t target = Range(-128 * cols, 127 * cols);
      for (int c = 0; c < cols; ++c) {
        const int left = cols - c - 1;
        int32_t v = target - 0;  // greedy: keep the remainder reachable
        int32_t lo = target - 127 * left, hi = target + 128 * left;
        v = std::max<int32_t>(-128, std::min<int32_t>(127, std::max(lo, std::min(hi, target / (left + 1)))));
        in[r * cols + c] = int8_t(v);
        target -= v;
      }
    }
    int temp_index[5], resolved_axis[2];
    std::vector<int32_t> temp_sum(rows);
    if (!bert::FastMean(in.data(), dims, 3, axis, 1, izp, iscale, ozp, oscale, fast.data())) { ++skipped; continue; }
    ++handled;
    reference_ops::QuantizedMeanOrSumExtraArgs<int8_t, int32_t>(
        in.data(), izp, iscale, dims, 3, ref.data(), oscale, 0, 0, ozp, out_dims, 3, axis, 1, true,
        temp_index, resolved_axis, temp_sum.data(), false);
    if (memcmp(fast.data(), ref.data(), rows) != 0 && ++failures < 10) printf("FAIL MEANSUMS it=%d cols=%d\n", it, cols);
  }
}

static void TestSoftmax(int iterations) {
  for (int it = 0; it < iterations; ++it) {
    int rows = Range(1, 60), cols = Range(1, 200);
    RuntimeShape shape = S({1, rows, cols});
    std::vector<int8_t> in(rows * cols), fast(rows * cols, 1), ref(rows * cols, 2);
    Fill(in, Range(0, 2));
    if (Rand() % 3 == 0) for (int r = 0; r < rows; ++r) in[r * cols + Range(0, cols - 1)] = 127;
    if (Rand() % 2 == 0) {  // flat rows exercise the shared flat result
      for (int r = 0; r < rows; ++r) {
        if (Rand() % 2) memset(in.data() + r * cols, Range(-128, 127), cols);
      }
    }
    if (Rand() % 2 == 0) {  // repeated rows exercise the row reuse
      for (int r = 1; r < rows; ++r) {
        if (Rand() % 2) memcpy(in.data() + r * cols, in.data() + Range(0, r - 1) * cols, cols);
      }
    }
    SoftmaxParams p = {};
    const double beta = Rand() % 3 ? 1.0 : 0.25 * Range(1, 16);
    const double scale = 0.0005 * Range(1, 800);
    int shift;
    PreprocessSoftmaxScaling(beta, scale, 5, &p.input_multiplier, &shift);
    p.input_left_shift = shift;
    p.diff_min = -1.0 * CalculateInputRadius(5, shift);
    if (!bert::FastSoftmax(p, shape, in.data(), shape, fast.data())) { ++skipped; continue; }
    ++handled;
    reference_ops::Softmax(p, shape, in.data(), shape, ref.data());
    if (memcmp(fast.data(), ref.data(), fast.size()) != 0 && ++failures < 10)
      printf("FAIL SOFTMAX it=%d rows=%d cols=%d scale=%g beta=%g\n", it, rows, cols, scale, beta);
  }
}

int main(int argc, char** argv) {
  const int n = argc > 1 ? atoi(argv[1]) : 2000;
  for (int op = 0; op < 4; ++op) TestBinary(op, n);
  TestMean(n);
  TestMeanSums(n / 10 + 1);
  TestSoftmax(n);
  printf("handled=%d skipped=%d failures=%d\n", handled, skipped, failures);
  return failures != 0;
}
