#include "bert_ops.h"

#include <stdio.h>
#include <string.h>

#include "bert_plan.h"
#include "tensorflow/lite/c/common.h"
#include "tensorflow/lite/kernels/internal/common.h"
#include "tensorflow/lite/kernels/internal/cppmath.h"
#include "tensorflow/lite/kernels/internal/max.h"
#include "tensorflow/lite/kernels/internal/min.h"
#include "tensorflow/lite/kernels/kernel_util.h"

namespace bert {
namespace {
unsigned fast_calls, verify_mismatches;

#ifdef BERT_VERIFY_FAST
int8_t stash[1 << 18];
int stash_size;
const char* stash_name;
#endif

// Called once a fast path has filled `output`. In verify mode the result is
// stashed and false is returned so the reference kernel also runs.
bool Done(const char* name, const int8_t* output, int size) {
  ++fast_calls;
#ifdef BERT_VERIFY_FAST
  if (size > int(sizeof(stash))) {
    printf("VERIFY %s: %d bytes do not fit the stash\n", name, size);
    ++verify_mismatches;
    return false;
  }
  memcpy(stash, output, size);
  stash_size = size;
  stash_name = name;
  return false;
#else
  (void)name; (void)output; (void)size;
  return true;
#endif
}

// Word access to int8 tensor data.
typedef uint32_t __attribute__((may_alias)) AliasedWord;

// How one input walks through an output viewed as rows x cols.
struct Operand {
  const int8_t* data;
  int row_step;  // elements to advance per output row
  int col_step;  // 0: one value per row, 1: one value per column
  bool scalar() const { return row_step == 0 && col_step == 0; }
  bool full(int cols) const { return row_step == cols && col_step == 1; }
};

bool Classify(const tflite::RuntimeShape& shape, const int8_t* data, int rows,
              int cols, Operand* operand) {
  const int dims = shape.DimensionsCount();
  const int size = shape.FlatSize();
  const int last = dims ? shape.Dims(dims - 1) : 1;
  operand->data = data;
  if (size == rows * cols) {
    operand->row_step = cols;
    operand->col_step = 1;
  } else if (size == 1) {
    operand->row_step = operand->col_step = 0;
  } else if (size == cols && last == cols) {
    operand->row_step = 0;
    operand->col_step = 1;
  } else if (size == rows && last == 1) {
    operand->row_step = 1;
    operand->col_step = 0;
  } else {
    return false;
  }
  return true;
}

// An attention score op in a constant-attention layer (see bert_plan.h). The
// score tensor itself is never written: every one of its rows equals
// g_plan.row, which this advances through the op.
template <typename Op>
bool ScoreRow(const Operand& a, const Operand& b, int cols, Op op) {
  Plan& plan = g_plan;
  const bool a_is_scores = a.full(cols);
  if (a_is_scores == b.full(cols)) PlanFatal("unexpected attention score op");
  const Operand& other = a_is_scores ? b : a;
  if (other.row_step != 0) PlanFatal("unexpected attention score operand");
  if (!plan.row_valid) {
    // The score scale. Its input (Q.K^T) was skipped, which is only sound
    // because the op yields the same value for every possible input.
    if (!other.scalar()) PlanFatal("score scale is not a scalar op");
    const int8_t scale = *other.data;
    const int8_t value = a_is_scores ? op(0, scale) : op(scale, 0);
    for (int v = -128; v < 128; ++v) {
      const int8_t probe =
          a_is_scores ? op(int8_t(v), scale) : op(scale, int8_t(v));
      if (probe != value) PlanFatal("score scale is not constant");
    }
    for (int j = 0; j < cols; ++j) plan.row[j] = value;
    plan.row_valid = true;
    return true;
  }
  for (int j = 0; j < cols; ++j) {
    const int8_t o = other.data[j * other.col_step];
    plan.row[j] = a_is_scores ? op(plan.row[j], o) : op(o, plan.row[j]);
  }
  return true;
}

// Applies op(x, y) -> int8 over two broadcast inputs. `op` must be a pure
// function of its two int8 arguments.
template <typename Op>
bool Binary(const char* name, const tflite::RuntimeShape& shape1,
            const int8_t* input1, const tflite::RuntimeShape& shape2,
            const int8_t* input2, const tflite::RuntimeShape& output_shape,
            int8_t* output, Op op) {
  const int dims = output_shape.DimensionsCount();
  const int total = output_shape.FlatSize();
  const int cols = dims ? output_shape.Dims(dims - 1) : 1;
  if (total < 1 || cols < 1) return false;
  const int rows = total / cols;
  Operand a, b;
  if (!Classify(shape1, input1, rows, cols, &a) ||
      !Classify(shape2, input2, rows, cols, &b)) {
    return false;
  }
  if (g_plan.dead_scores && PlanIsScores(output_shape)) {
    return ScoreRow(a, b, cols, op);
  }
  // In the tail only the first token row is still needed.
  const int active_rows = PlanRows(rows);
  const int active = active_rows * cols;
  // A scalar operand turns the op into a 256-entry lookup of the other one.
  if (active >= 512 && (a.scalar() != b.scalar()) &&
      (a.scalar() ? b.full(cols) : a.full(cols))) {
    int8_t lut[256];
    if (b.scalar()) {
      for (int v = -128; v < 128; ++v) lut[uint8_t(v)] = op(int8_t(v), *input2);
    } else {
      for (int v = -128; v < 128; ++v) lut[uint8_t(v)] = op(*input1, int8_t(v));
    }
    const uint8_t* in =
        reinterpret_cast<const uint8_t*>(b.scalar() ? input1 : input2);
#pragma GCC unroll 4
    for (int i = 0; i < active; ++i) output[i] = lut[in[i]];
    return Done(name, output, active);
  }
  // A per-column vector with only a few distinct values (an attention mask)
  // against a full tensor: one 256-entry lookup per distinct value.
  const bool a_col_vector = a.row_step == 0 && a.col_step == 1;
  const bool b_col_vector = b.row_step == 0 && b.col_step == 1;
  const int kMaxColumns = 512, kMaxDistinct = 8;
  if (active_rows > 1 && cols <= kMaxColumns &&
      ((a_col_vector && b.full(cols)) || (b_col_vector && a.full(cols)))) {
    const int8_t* vector = a_col_vector ? input1 : input2;
    int8_t slot_of[256];
    int8_t values[kMaxDistinct];
    int distinct = 0;
    for (int i = 0; i < 256; ++i) slot_of[i] = -1;
    for (int col = 0; col < cols && distinct <= kMaxDistinct; ++col) {
      int8_t& slot = slot_of[uint8_t(vector[col])];
      if (slot < 0) {
        if (distinct < kMaxDistinct) values[distinct] = vector[col];
        slot = int8_t(distinct++);
      }
    }
    if (distinct <= kMaxDistinct && distinct * 256 * 2 <= active) {
      static int8_t luts[kMaxDistinct][256];
      const int8_t* column_lut[kMaxColumns];
      for (int k = 0; k < distinct; ++k) {
        for (int v = -128; v < 128; ++v) {
          luts[k][uint8_t(v)] = a_col_vector ? op(values[k], int8_t(v))
                                             : op(int8_t(v), values[k]);
        }
      }
      for (int col = 0; col < cols; ++col) {
        column_lut[col] = luts[slot_of[uint8_t(vector[col])]];
      }
      const uint8_t* in =
          reinterpret_cast<const uint8_t*>(a_col_vector ? input2 : input1);
      int8_t* out = output;
      for (int r = 0; r < active_rows; ++r) {
#pragma GCC unroll 4
        for (int col = 0; col < cols; ++col) out[col] = column_lut[col][in[col]];
        in += cols;
        out += cols;
      }
      return Done(name, output, active);
    }
  }

  // One value per row combined with a vector shared by every row: rows with
  // the same scalar are identical, so each distinct row is computed only once.
  const bool a_row_scalar = a.row_step == 1 && a.col_step == 0;
  const bool b_row_scalar = b.row_step == 1 && b.col_step == 0;
  const bool memoize =
      active_rows > 1 && cols >= 16 &&
      ((a_row_scalar && b.row_step == 0) || (b_row_scalar && a.row_step == 0));
  const int8_t* row_scalars = a_row_scalar ? a.data : b.data;
  // One value per row against a full row (see below). Rows whose scalar and
  // full-operand contents both repeat an earlier row are copied from it.
  const bool scalar_vs_full =
      cols >= 64 &&
      ((a_row_scalar && b.full(cols)) || (b_row_scalar && a.full(cols)));
  int first_row[256];
  if (memoize || scalar_vs_full) {
    for (int i = 0; i < 256; ++i) first_row[i] = -1;
  }
  // A full row against a vector shared by every row: the output row depends
  // on the full row's contents only, so repeated rows are copied. Candidates
  // are found through a small table indexed by a hash of the row.
  const bool vector_vs_full =
      active_rows > 1 && cols >= 64 && (cols & 3) == 0 &&
      ((a.row_step == 0 && b.full(cols)) || (b.row_step == 0 && a.full(cols)));
  const int8_t* full_rows = a.full(cols) ? a.data : b.data;
  const int kHashSlots = 64;
  int16_t hashed_row[kHashSlots];
  if (vector_vs_full) {
    for (int i = 0; i < kHashSlots; ++i) hashed_row[i] = -1;
  }
  int8_t* out = output;
  for (int r = 0; r < active_rows; ++r) {
    if (memoize) {
      int& first = first_row[uint8_t(row_scalars[r])];
      if (first >= 0) {
        memcpy(out, output + first * cols, cols);
        out += cols;
        continue;
      }
      first = r;
    }
    const int8_t* pa = a.data + r * a.row_step;
    const int8_t* pb = b.data + r * b.row_step;
    if (vector_vs_full && r < 32767) {
      const int8_t* row = full_rows + r * cols;
      if ((reinterpret_cast<uintptr_t>(row) & 3) == 0) {
        const AliasedWord* words = reinterpret_cast<const AliasedWord*>(row);
        uint32_t hash = 0;
#pragma GCC unroll 4
        for (int w = 0; w < cols / 4; ++w) hash = hash * 31 + words[w];
        int16_t& slot = hashed_row[(hash ^ (hash >> 16)) % kHashSlots];
        if (slot >= 0 && memcmp(row, full_rows + slot * cols, cols) == 0) {
          memcpy(out, output + slot * cols, cols);
          out += cols;
          continue;
        }
        slot = int16_t(r);
      }
    }
    // One value per row against a full row: the op is a function of the full
    // operand alone, so evaluate it once per distinct value in the row.
    if (scalar_vs_full) {
      int& first = first_row[uint8_t(row_scalars[r])];
      if (first >= 0 && memcmp(full_rows + r * cols, full_rows + first * cols,
                               cols) == 0) {
        memcpy(out, output + first * cols, cols);
        out += cols;
        continue;
      }
      if (first < 0) first = r;
      const int kEmpty = 0x7fff;
      int16_t row_lut[256];
      for (int i = 0; i < 256; ++i) row_lut[i] = kEmpty;
      const uint8_t* in =
          reinterpret_cast<const uint8_t*>(a_row_scalar ? pb : pa);
      const int8_t scalar = a_row_scalar ? *pa : *pb;
#pragma GCC unroll 4
      for (int c = 0; c < cols; ++c) {
        const int v = in[c];
        int value = row_lut[v];
        if (__builtin_expect(value == kEmpty, 0)) {
          value = a_row_scalar ? op(scalar, int8_t(v)) : op(int8_t(v), scalar);
          row_lut[v] = int16_t(value);
        }
        out[c] = int8_t(value);
      }
      out += cols;
      continue;
    }
#pragma GCC unroll 4
    for (int c = 0; c < cols; ++c) {
      out[c] = op(*pa, *pb);
      pa += a.col_step;
      pb += b.col_step;
    }
    out += cols;
  }
  return Done(name, output, active);
}

// MultiplyByQuantizedMultiplier + output offset + clamp, valid for
// 0 <= multiplier and -31 <= shift <= 30.
//
// With P = x * multiplier, gemmlowp's SaturatingRoundingDoublingHighMul is
// high = floor((P + 2^30) / 2^31) whenever its saturating case (both operands
// INT32_MIN) cannot occur, and RoundingDivideByPOT(high, r) for r >= 1 is
// floor((high + 2^(r-1) - [high < 0]) / 2^r). Nesting the two floors gives
//   floor((P + 2^30 + 2^(30+r) - [high < 0] * 2^31) / 2^(31+r)),
// and [high < 0] = [P < -2^30] is [x < 0] for multiplier > 2^30 and [x < -1]
// for multiplier == 2^30. So the common case (normalized multiplier, pure
// right shift) needs one 64-bit add and only the upper word of the sum.
struct Requant {
  int32_t multiplier, mask, offset, min, max;
  int left, right;
  bool single;
  uint32_t k_low, k_borrow, range;
  int32_t k_high, negative_below;
  int high_shift;
  bool Init(int32_t mult, int shift, int32_t out_offset, int32_t lo, int32_t hi) {
    if (mult < 0 || shift < -31 || shift > 30 || lo > hi) return false;
    multiplier = mult;
    left = shift > 0 ? shift : 0;
    right = shift > 0 ? 0 : -shift;
    mask = int32_t((uint32_t(1) << right) - 1);
    offset = out_offset;
    min = lo;
    max = hi;
    range = uint32_t(hi - lo);
    single = left == 0 && right >= 1 && mult >= (int32_t(1) << 30);
    negative_below = mult == (int32_t(1) << 30) ? -1 : 0;
    const int64_t k = (int64_t(1) << 30) + (int64_t(1) << (30 + right));
    k_low = uint32_t(k);
    k_high = int32_t(k >> 32);
    // Subtracting 2^31 flips bit 31 of the low word and borrows from the high
    // word when that bit was clear.
    k_borrow = (k_low & 0x80000000u) ? 0u : ~0u;
    high_shift = right - 1;
    return true;
  }
  inline int8_t operator()(int32_t x) const {
    int32_t value;
    if (single) {
      const uint32_t sign = -uint32_t(x < negative_below);  // 0 or all ones
      const int64_t product = int64_t(x) * multiplier;
      const uint32_t add_low = k_low ^ (sign << 31);
      const uint32_t low = uint32_t(product) + add_low;
      const int32_t high = int32_t(product >> 32) + k_high +
                           int32_t(sign & k_borrow) + (low < add_low ? 1 : 0);
      value = (high >> high_shift) + offset;
    } else {
      const int32_t scaled = int32_t(uint32_t(x) << left);
      const int32_t high = int32_t(
          (int64_t(scaled) * multiplier + (int64_t(1) << 30)) >> 31);
      const int32_t remainder = high & mask;
      const int32_t threshold = (mask >> 1) + (high < 0 ? 1 : 0);
      value = (high >> right) + (remainder > threshold ? 1 : 0) + offset;
    }
    if (uint32_t(value - min) > range) value = value < min ? min : max;
    return int8_t(value);
  }
};

// Sum of `count` int8 values, four at a time: flipping the sign bits makes the
// bytes unsigned, and even/odd bytes accumulate in two 16-bit lanes that
// cannot overflow within 128 words (128 * 2 * 255 < 65536).
int32_t SumBytes(const int8_t* data, int count) {
  int32_t sum = 0;
  int i = 0;
  while (i < count && (reinterpret_cast<uintptr_t>(data + i) & 3)) {
    sum += data[i++];
  }
  const AliasedWord* words = reinterpret_cast<const AliasedWord*>(data + i);
  int remaining_words = (count - i) / 4;
  i += remaining_words * 4;
  while (remaining_words > 0) {
    const int block = remaining_words < 128 ? remaining_words : 128;
    uint32_t lanes = 0;
#pragma GCC unroll 4
    for (int w = 0; w < block; ++w) {
      const uint32_t v = words[w] ^ 0x80808080u;
      lanes += (v & 0x00ff00ffu) + ((v >> 8) & 0x00ff00ffu);
    }
    sum += int32_t((lanes & 0xffff) + (lanes >> 16)) - 512 * block;
    words += block;
    remaining_words -= block;
  }
  for (; i < count; ++i) sum += data[i];
  return sum;
}

// Per-value input scaling shared by Add, Sub and SquaredDifference.
void ScaleTable(int32_t offset, int left_shift, int32_t multiplier, int shift,
                int32_t* table) {
  for (int v = -128; v < 128; ++v) {
    table[uint8_t(v)] = tflite::MultiplyByQuantizedMultiplierSmallerThanOneExp(
        (offset + v) * (1 << left_shift), multiplier, shift);
  }
}

bool AddSub(const char* name, bool subtract, const tflite::ArithmeticParams& p,
            const tflite::RuntimeShape& shape1, const int8_t* input1,
            const tflite::RuntimeShape& shape2, const int8_t* input2,
            const tflite::RuntimeShape& output_shape, int8_t* output) {
  Requant requant;
  if (output_shape.FlatSize() < 1024 || p.output_shift > 0 ||
      p.input1_shift > 0 || p.input2_shift > 0 || p.input1_shift < -31 ||
      p.input2_shift < -31 ||
      !requant.Init(p.output_multiplier, p.output_shift, p.output_offset,
                    p.quantized_activation_min, p.quantized_activation_max)) {
    return false;
  }
  static int32_t table1[256], table2[256];
  ScaleTable(p.input1_offset, p.left_shift, p.input1_multiplier, p.input1_shift,
             table1);
  ScaleTable(p.input2_offset, p.left_shift, p.input2_multiplier, p.input2_shift,
             table2);
  if (subtract) {
    for (int i = 0; i < 256; ++i) table2[i] = -table2[i];
  }
  const int32_t* const t1 = table1;
  const int32_t* const t2 = table2;
  return Binary(name, shape1, input1, shape2, input2, output_shape, output,
                [=](int8_t x, int8_t y) -> int8_t {
                  return requant(t1[uint8_t(x)] + t2[uint8_t(y)]);
                });
}
}  // namespace

#ifdef BERT_REFERENCE_OPS
bool FastAdd(const tflite::ArithmeticParams&, const tflite::RuntimeShape&,
             const int8_t*, const tflite::RuntimeShape&, const int8_t*,
             const tflite::RuntimeShape&, int8_t*) { return false; }
bool FastSub(const tflite::ArithmeticParams&, const tflite::RuntimeShape&,
             const int8_t*, const tflite::RuntimeShape&, const int8_t*,
             const tflite::RuntimeShape&, int8_t*) { return false; }
bool FastMul(const tflite::ArithmeticParams&, const tflite::RuntimeShape&,
             const int8_t*, const tflite::RuntimeShape&, const int8_t*,
             const tflite::RuntimeShape&, int8_t*) { return false; }
bool FastSquaredDifference(const tflite::ArithmeticParams&,
                           const tflite::RuntimeShape&, const int8_t*,
                           const tflite::RuntimeShape&, const int8_t*,
                           const tflite::RuntimeShape&, int8_t*) { return false; }
bool FastMean(const int8_t*, const int*, int, const int*, int, int32_t, float,
              int32_t, float, int8_t*) { return false; }
bool FastSoftmax(const tflite::SoftmaxParams&, const tflite::RuntimeShape&,
                 const int8_t*, const tflite::RuntimeShape&, int8_t*) {
  return false;
}
#else
bool FastAdd(const tflite::ArithmeticParams& params,
             const tflite::RuntimeShape& shape1, const int8_t* input1,
             const tflite::RuntimeShape& shape2, const int8_t* input2,
             const tflite::RuntimeShape& output_shape, int8_t* output) {
  return AddSub("ADD", false, params, shape1, input1, shape2, input2,
                output_shape, output);
}

bool FastSub(const tflite::ArithmeticParams& params,
             const tflite::RuntimeShape& shape1, const int8_t* input1,
             const tflite::RuntimeShape& shape2, const int8_t* input2,
             const tflite::RuntimeShape& output_shape, int8_t* output) {
  return AddSub("SUB", true, params, shape1, input1, shape2, input2,
                output_shape, output);
}

bool FastMul(const tflite::ArithmeticParams& p,
             const tflite::RuntimeShape& shape1, const int8_t* input1,
             const tflite::RuntimeShape& shape2, const int8_t* input2,
             const tflite::RuntimeShape& output_shape, int8_t* output) {
  Requant requant;
  if (output_shape.FlatSize() < 1024 ||
      !requant.Init(p.output_multiplier, p.output_shift, p.output_offset,
                    p.quantized_activation_min, p.quantized_activation_max)) {
    return false;
  }
  const int32_t offset1 = p.input1_offset, offset2 = p.input2_offset;
  return Binary("MUL", shape1, input1, shape2, input2, output_shape, output,
                [=](int8_t x, int8_t y) -> int8_t {
                  return requant((offset1 + x) * (offset2 + y));
                });
}

bool FastSquaredDifference(const tflite::ArithmeticParams& p,
                           const tflite::RuntimeShape& shape1,
                           const int8_t* input1,
                           const tflite::RuntimeShape& shape2,
                           const int8_t* input2,
                           const tflite::RuntimeShape& output_shape,
                           int8_t* output) {
  Requant requant;
  if (output_shape.FlatSize() < 1024 || p.output_shift > 0 ||
      p.input1_shift > 0 || p.input2_shift > 0 || p.input1_shift < -31 ||
      p.input2_shift < -31 ||
      !requant.Init(p.output_multiplier, p.output_shift, p.output_offset,
                    p.quantized_activation_min, p.quantized_activation_max)) {
    return false;
  }
  static int32_t table1[256], table2[256];
  ScaleTable(p.input1_offset, p.left_shift, p.input1_multiplier, p.input1_shift,
             table1);
  ScaleTable(p.input2_offset, p.left_shift, p.input2_multiplier, p.input2_shift,
             table2);
  const int32_t* const t1 = table1;
  const int32_t* const t2 = table2;
  return Binary("SQUARED_DIFFERENCE", shape1, input1, shape2, input2,
                output_shape, output, [=](int8_t x, int8_t y) -> int8_t {
                  const int32_t diff = t1[uint8_t(x)] - t2[uint8_t(y)];
                  return requant(diff * diff);
                });
}

bool FastMean(const int8_t* input, const int* input_dims, int input_num_dims,
              const int* axis, int num_axis, int32_t input_zero_point,
              float input_scale, int32_t output_zero_point, float output_scale,
              int8_t* output) {
  if (input_num_dims < 1 || num_axis != 1 ||
      (axis[0] != input_num_dims - 1 && axis[0] != -1)) {
    return false;
  }
  const int cols = input_dims[input_num_dims - 1];
  int rows = 1;
  for (int i = 0; i < input_num_dims - 1; ++i) rows *= input_dims[i];
  if (cols < 1 || rows < 1) return false;
  const bool same_quantization = input_zero_point == output_zero_point &&
                                 input_scale == output_scale;
  // The tail below repeats reference_ops::Mean / QuantizedMeanOrSum verbatim.
  const size_t num_elements_in_axis = static_cast<size_t>(cols);
  const float scale = input_scale / output_scale;
  const float bias = -input_zero_point * scale;
  const int active_rows = PlanRows(rows);
  for (int r = 0; r < active_rows; ++r) {
    const int32_t sum = SumBytes(input + r * cols, cols);
    if (same_quantization) {
      output[r] = static_cast<int8_t>(
          sum / static_cast<int32_t>(num_elements_in_axis));
    } else {
      float float_mean = static_cast<float>(sum) /
                         static_cast<float>(num_elements_in_axis);
      float result = tflite::TfLiteMin(
          tflite::TfLiteRound(float_mean * scale + bias) + output_zero_point,
          static_cast<float>(std::numeric_limits<int8_t>::max()));
      result = tflite::TfLiteMax(
          result, static_cast<float>(std::numeric_limits<int8_t>::min()));
      output[r] = static_cast<int8_t>(result);
    }
  }
  // Keep the rows nobody needs well-defined for the small ops that follow.
  for (int r = active_rows; r < rows; ++r) output[r] = output[0];
  return Done("MEAN", output, rows);
}

bool FastSoftmax(const tflite::SoftmaxParams& params,
                 const tflite::RuntimeShape& input_shape, const int8_t* input,
                 const tflite::RuntimeShape& output_shape, int8_t* output) {
  // Same fixed-point formats as reference_ops::Softmax.
  static const int kScaledDiffIntegerBits = 5;
  static const int kAccumulationIntegerBits = 12;
  using FixedPointScaledDiff =
      gemmlowp::FixedPoint<int32_t, kScaledDiffIntegerBits>;
  using FixedPoint0 = gemmlowp::FixedPoint<int32_t, 0>;

  const int dims = input_shape.DimensionsCount();
  if (dims < 1 || input_shape.FlatSize() != output_shape.FlatSize()) {
    return false;
  }
  const int depth = input_shape.Dims(dims - 1);
  if (depth < 1) return false;
  const int outer = input_shape.FlatSize() / depth;

  // exp() of every possible (input - row max), cached across calls.
  static int32_t exp_q0[256];   // exp in Q0.31; 0 marks "below diff_min"
  static int32_t exp_acc[256];  // the same value rescaled for accumulation
  static bool exp_valid[256];
  static bool cached;
  static int32_t cached_multiplier, cached_shift;
  static int cached_diff_min;
  if (!cached || cached_multiplier != params.input_multiplier ||
      cached_shift != params.input_left_shift ||
      cached_diff_min != params.diff_min) {
    for (int d = 0; d < 256; ++d) {
      exp_valid[d] = -d >= params.diff_min;
      exp_q0[d] = exp_acc[d] = 0;
      if (!exp_valid[d]) continue;
      const int32_t rescaled = tflite::MultiplyByQuantizedMultiplierGreaterThanOne(
          -d, params.input_multiplier, params.input_left_shift);
      const FixedPoint0 e = gemmlowp::exp_on_negative_values(
          FixedPointScaledDiff::FromRaw(rescaled));
      exp_q0[d] = e.raw();
      exp_acc[d] = gemmlowp::Rescale<kAccumulationIntegerBits>(e).raw();
    }
    cached = true;
    cached_multiplier = params.input_multiplier;
    cached_shift = params.input_left_shift;
    cached_diff_min = params.diff_min;
  }

  // Constant-attention layer: one row stands for the whole tensor.
  const bool score_row = g_plan.dead_scores && PlanIsScores(input_shape);
  int8_t probabilities[Plan::kMaxSequence];
  if (score_row) {
    if (!g_plan.row_valid) PlanFatal("softmax before the attention scores");
    input = g_plan.row;
    output = probabilities;
  }
  const int active_rows = score_row ? 1 : outer;

  for (int i = 0; i < active_rows; ++i) {
    const int8_t* in = input + i * depth;
    int8_t* out = output + i * depth;
    int32_t max_in_row = -128;
#pragma GCC unroll 4
    for (int c = 0; c < depth; ++c) {
      if (in[c] > max_in_row) max_in_row = in[c];
    }
    int32_t sum_of_exps = 0;
#pragma GCC unroll 4
    for (int c = 0; c < depth; ++c) sum_of_exps += exp_acc[max_in_row - in[c]];

    int num_bits_over_unit;
    const int32_t shifted_scale = tflite::GetReciprocal(
        sum_of_exps, kAccumulationIntegerBits, &num_bits_over_unit);
    const int exponent = num_bits_over_unit + 31 - 8;
    if (shifted_scale < 0 || exponent < 1 || exponent > 31) {
      // Outside the range of the simplified arithmetic below: reference path.
      for (int c = 0; c < depth; ++c) {
        const int d = max_in_row - in[c];
        if (!exp_valid[d]) { out[c] = -128; continue; }
        const int32_t unsat = gemmlowp::RoundingDivideByPOT(
            (FixedPoint0::FromRaw(shifted_scale) * FixedPoint0::FromRaw(exp_q0[d]))
                .raw(), exponent);
        const int32_t shifted = unsat - 128;
        out[c] = int8_t(shifted > 127 ? 127 : shifted < -128 ? -128 : shifted);
      }
      continue;
    }
    // Both factors are non-negative, so with P their product the doubling
    // high multiply is floor((P + 2^30) / 2^31) and the rounding shift by e
    // adds 2^(e-1) before flooring: together floor((P + 2^30 + 2^(30+e)) /
    // 2^(31+e)), i.e. one 64-bit add and a shift of the upper word. Entries
    // below diff_min hold exp = 0, which yields the required -128.
    const int64_t rounding =
        (int64_t(1) << 30) + (int64_t(1) << (30 + exponent));
    const int high_shift = exponent - 1;
#pragma GCC unroll 4
    for (int c = 0; c < depth; ++c) {
      const int64_t product =
          int64_t(shifted_scale) * exp_q0[max_in_row - in[c]] + rounding;
      const int32_t shifted = (int32_t(product >> 32) >> high_shift) - 128;
      out[c] = int8_t(shifted > 127 ? 127 : shifted);
    }
  }
  if (score_row) {
    memcpy(g_plan.row, probabilities, depth);
    g_plan.dead_scores = false;
    g_plan.uniform = true;
    return true;
  }
  return Done("SOFTMAX", output, outer * depth);
}
#endif  // BERT_REFERENCE_OPS

void TransposeLastTwo(const tflite::RuntimeShape& input_shape,
                      const int8_t* input, int8_t* output) {
  const int dims = input_shape.DimensionsCount();
  const int rows = input_shape.Dims(dims - 2);
  const int cols = input_shape.Dims(dims - 1);
  const int size = rows * cols;
  const int batches = size ? input_shape.FlatSize() / size : 0;
  for (int batch = 0; batch < batches; ++batch) {
    for (int r = 0; r < rows; ++r) {
      const int8_t* src = input + r * cols;
      int8_t* dst = output + r;
#pragma GCC unroll 4
      for (int col = 0; col < cols; ++col) {
        *dst = src[col];
        dst += rows;
      }
    }
    input += size;
    output += size;
  }
}

void PrepareMul(const TfLiteTensor* input1, const TfLiteTensor* input2,
                const TfLiteTensor* output, int32_t output_multiplier,
                int output_shift, int32_t input1_zero_point,
                int32_t input2_zero_point, int32_t output_zero_point,
                int32_t activation_min, int32_t activation_max) {
  // Only the scalar scaling of an attention score tensor [1, heads, T, T].
  if (output->type != kTfLiteInt8 || output->dims->size != 4 ||
      output->dims->data[0] != 1 ||
      output->dims->data[2] != output->dims->data[3]) {
    return;
  }
  const bool scalar_is_second = tflite::NumElements(input2) == 1;
  const TfLiteTensor* scalar = scalar_is_second ? input2 : input1;
  const TfLiteTensor* scores = scalar_is_second ? input1 : input2;
  if (tflite::NumElements(scalar) != 1 ||
      tflite::NumElements(scores) != tflite::NumElements(output)) {
    return;
  }
  // Same arithmetic as FastMul: is the result the same for every input?
  bool constant = false;
  Requant requant;
  if (scalar->allocation_type == kTfLiteMmapRo && scalar->data.int8 != nullptr &&
      requant.Init(output_multiplier, output_shift, output_zero_point,
                   activation_min, activation_max)) {
    const int32_t scalar_value =
        scalar->data.int8[0] -
        (scalar_is_second ? input2_zero_point : input1_zero_point);
    const int32_t scores_zero_point =
        scalar_is_second ? input1_zero_point : input2_zero_point;
    const int8_t first = requant((-128 - scores_zero_point) * scalar_value);
    constant = true;
    for (int v = -127; v < 128; ++v) {
      if (requant((v - scores_zero_point) * scalar_value) != first) {
        constant = false;
        break;
      }
    }
  }
  PlanPrepareScale(output->dims->data[3], constant);
}

void VerifyFast(const int8_t* reference_output) {
#ifdef BERT_VERIFY_FAST
  if (stash_size == 0) return;
  if (memcmp(stash, reference_output, stash_size) != 0) {
    int first = 0;
    while (stash[first] == reference_output[first]) ++first;
    printf("VERIFY %s MISMATCH: %d bytes, first at %d (fast=%d ref=%d)\n",
           stash_name, stash_size, first, stash[first], reference_output[first]);
    ++verify_mismatches;
  }
  stash_size = 0;
#else
  (void)reference_output;
#endif
}

void ResetOpMetrics() { fast_calls = verify_mismatches = 0; }
void PrintOpMetrics() {
  printf("CPU fast-path ops=%u", fast_calls);
#ifdef BERT_VERIFY_FAST
  printf(" (verify mode: mismatches=%u)", verify_mismatches);
#endif
  putchar('\n');
}
}  // namespace bert
