#include "bert_ops.h"

#include <stdio.h>
#include <string.h>

#include "bert_accel.h"
#include "bert_plan.h"
#include "tensorflow/lite/c/common.h"
#include "tensorflow/lite/kernels/internal/common.h"
#include "tensorflow/lite/kernels/internal/cppmath.h"
#include "tensorflow/lite/kernels/internal/max.h"
#include "tensorflow/lite/kernels/internal/min.h"
#include "tensorflow/lite/kernels/kernel_util.h"

namespace bert {
namespace {
BERT_ZEROED unsigned fast_calls, verify_mismatches;

#ifdef BERT_VERIFY_FAST
int8_t stash[1 << 18];
BERT_ZEROED int stash_size;
BERT_ZEROED const char* stash_name;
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

// True when all `count` bytes at `data` are equal, checked a word at a time.
bool AllEqual(const int8_t* data, int count) {
  const int8_t value = data[0];
  int i = 1;
  while (i < count && (reinterpret_cast<uintptr_t>(data + i) & 3)) {
    if (data[i++] != value) return false;
  }
  const uint32_t pattern = uint8_t(value) * 0x01010101u;
  for (; i + 4 <= count; i += 4) {
    if (*reinterpret_cast<const AliasedWord*>(data + i) != pattern) return false;
  }
  for (; i < count; ++i) {
    if (data[i] != value) return false;
  }
  return true;
}

void FillBytes(int8_t* data, int8_t value, int count) {
  int i = 0;
  while (i < count && (reinterpret_cast<uintptr_t>(data + i) & 3)) {
    data[i++] = value;
  }
  const uint32_t pattern = uint8_t(value) * 0x01010101u;
  for (; i + 4 <= count; i += 4) {
    *reinterpret_cast<AliasedWord*>(data + i) = pattern;
  }
  while (i < count) data[i++] = value;
}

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

// Row sums of the tensor the NPU produced last (see InvalidateRowSums).
struct RowSums {
  const int8_t* tensor;
  int rows, cols;
  int32_t sums[Plan::kMaxSequence];
} row_sums;

// Runs the op on the NPU's element-wise engine when the operands allow it:
// one operand is streamed from memory (it must be a full tensor) and the other
// is a full tensor, a scalar, one value per row or one vector for all rows.
bool TryMap(const MapOp* spec, const Operand& a, const Operand& b,
            int8_t* output, int active_rows, int cols) {
  const int kBlock = 1024;
  const int active = active_rows * cols;
  if (spec == nullptr || !MapEnabled() || active < 64) return false;
  const auto aligned = [](const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 3) == 0;
  };
  const auto is_vector = [](const Operand& o) {
    return o.row_step == 0 && o.col_step == 1;
  };
  // The streamed operand is a full tensor, or one vector repeated for every
  // row while the other operand supplies one value per row.
  const bool a_row_scalar = a.row_step == 1 && a.col_step == 0;
  const bool b_row_scalar = b.row_step == 1 && b.col_step == 0;
  const bool vector_stream = (is_vector(a) && b_row_scalar) ||
                             (is_vector(b) && a_row_scalar);
  const bool swap = vector_stream ? is_vector(b) : !a.full(cols);
  const Operand& stream = swap ? b : a;
  Operand other = swap ? a : b;
  if ((!vector_stream && !stream.full(cols)) || !aligned(stream.data) ||
      !aligned(output)) {
    return false;
  }
  // A shared vector whose entries are all equal is just a scalar.
  if (is_vector(other)) {
    bool all_equal = true;
    for (int i = 1; i < cols && all_equal; ++i) {
      all_equal = other.data[i] == other.data[0];
    }
    if (all_equal) other.col_step = 0;
  }
  const bool row_scalar = other.row_step == 1 && other.col_step == 0;
  const bool column_vector = is_vector(other);
  const bool flat = !vector_stream && (other.full(cols) || other.scalar());
  if (other.full(cols) && !aligned(other.data)) return false;
  if (!flat && (cols & 3) != 0) return false;  // rows must stay word aligned
  if (column_vector && (cols > kBlock || !aligned(other.data))) return false;
  if (!flat && !row_scalar && !column_vector) return false;

  MapOp op = *spec;
  if (swap) {
    op.table_a = spec->table_b;
    op.table_b = spec->table_a;
    op.a_offset = spec->b_offset;
    op.b_offset = spec->a_offset;
  }
  MapBegin(op, output, active);
  const bool record = active_rows <= Plan::kMaxSequence && cols <= kBlock &&
                      (cols & 3) == 0;
  if (flat && record && !other.scalar()) {
    // Row by row rather than in the largest blocks, to collect row sums.
    MapSetup(cols, nullptr);
    for (int r = 0; r < active_rows; ++r) {
      MapLoadB(other.data + r * cols);
      MapRun(stream.data + r * cols, output + r * cols);
      row_sums.sums[r] = MapSum();
    }
  } else if (flat) {
    const int8_t* constant = other.scalar() ? other.data : nullptr;
    int configured = 0;
    for (int done = 0; done < active; done += kBlock) {
      const int count = active - done < kBlock ? active - done : kBlock;
      if (count != configured) MapSetup(configured = count, constant);
      if (!constant) MapLoadB(other.data + done);
      MapRun(stream.data + done, output + done);
    }
  } else if (row_scalar) {
    for (int r = 0; r < active_rows; ++r) {
      for (int done = 0; done < cols; done += kBlock) {
        const int count = cols - done < kBlock ? cols - done : kBlock;
        MapSetup(count, other.data + r);
        MapRun(stream.data + r * stream.row_step + done,
               output + r * cols + done);
      }
      if (record) row_sums.sums[r] = MapSum();
    }
  } else {
    MapSetup(cols, nullptr);
    MapLoadB(other.data);
    for (int r = 0; r < active_rows; ++r) {
      MapRun(stream.data + r * stream.row_step, output + r * cols);
      if (record) row_sums.sums[r] = MapSum();
    }
  }
  if (record && !(flat && other.scalar())) {
    row_sums.tensor = output;
    row_sums.rows = active_rows;
    row_sums.cols = cols;
  }
  MapEnd();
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
            int8_t* output, Op op, const MapOp* map) {
  const int dims = output_shape.DimensionsCount();
  const int total = output_shape.FlatSize();
  const int cols = dims ? output_shape.Dims(dims - 1) : 1;
  if (total < 1 || cols < 1) return false;
  const int rows = total / cols;
  InvalidateRowSums();
  Operand a, b;
  if (!Classify(shape1, input1, rows, cols, &a) ||
      !Classify(shape2, input2, rows, cols, &b)) {
    return false;
  }
  if (g_plan.dead_scores && PlanIsScores(output_shape)) {
    return ScoreRow(a, b, cols, op);
  }
  // A tensor stored as a single row (all of its rows are equal).
  if (g_plan.shared_row != nullptr) {
    if (a.data == g_plan.shared_row && a.full(cols)) a.row_step = 0;
    if (b.data == g_plan.shared_row && b.full(cols)) b.row_step = 0;
    g_plan.shared_row = nullptr;
  }
  // In the tail only the first token row is still needed.
  const int active_rows = PlanRows(rows);
  const int active = active_rows * cols;
  if (TryMap(map, a, b, output, active_rows, cols)) {
    return Done(name, output, active);
  }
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

// Scaled-input tables are a function of four op constants, so each is built
// once and kept (the NPU also loads them straight from here).
const int32_t* CachedScaleTable(int32_t offset, int left_shift,
                                int32_t multiplier, int shift, bool negate) {
  struct Entry {
    int32_t offset, multiplier;
    int left_shift, shift;
    bool negate;
    int32_t table[256];
  };
  const int kEntries = 192;
  static Entry entries[kEntries];
  static BERT_ZEROED int used;
  for (int i = 0; i < used; ++i) {
    const Entry& e = entries[i];
    if (e.offset == offset && e.multiplier == multiplier &&
        e.left_shift == left_shift && e.shift == shift && e.negate == negate) {
      return e.table;
    }
  }
  static Entry scratch[2];
  static BERT_ZEROED int next_scratch;
  Entry& e = used < kEntries ? entries[used++] : scratch[next_scratch ^= 1];
  e.offset = offset;
  e.multiplier = multiplier;
  e.left_shift = left_shift;
  e.shift = shift;
  e.negate = negate;
  ScaleTable(offset, left_shift, multiplier, shift, e.table);
  if (negate) {
    for (int i = 0; i < 256; ++i) e.table[i] = -e.table[i];
  }
  return e.table;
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
  const int32_t* const t1 = CachedScaleTable(
      p.input1_offset, p.left_shift, p.input1_multiplier, p.input1_shift, false);
  const int32_t* const t2 = CachedScaleTable(
      p.input2_offset, p.left_shift, p.input2_multiplier, p.input2_shift,
      subtract);
  const MapOp map = {0, t1, t2, 0, 0, p.output_multiplier,
                     p.output_shift, p.output_offset,
                     p.quantized_activation_min, p.quantized_activation_max};
  return Binary(name, shape1, input1, shape2, input2, output_shape, output,
                [=](int8_t x, int8_t y) -> int8_t {
                  return requant(t1[uint8_t(x)] + t2[uint8_t(y)]);
                }, &map);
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
void PrepareMean(int32_t, float, int32_t, float, int) {}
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
  const MapOp map = {1, nullptr, nullptr, offset1, offset2, p.output_multiplier,
                     p.output_shift, p.output_offset,
                     p.quantized_activation_min, p.quantized_activation_max};
  const bool map_ok = offset1 >= -256 && offset1 <= 255 && offset2 >= -256 &&
                      offset2 <= 255;
  return Binary("MUL", shape1, input1, shape2, input2, output_shape, output,
                [=](int8_t x, int8_t y) -> int8_t {
                  return requant((offset1 + x) * (offset2 + y));
                }, map_ok ? &map : nullptr);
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
  const int32_t* const t1 = CachedScaleTable(
      p.input1_offset, p.left_shift, p.input1_multiplier, p.input1_shift, false);
  const int32_t* const t2 = CachedScaleTable(
      p.input2_offset, p.left_shift, p.input2_multiplier, p.input2_shift, false);
  const MapOp map = {2, t1, t2, 0, 0, p.output_multiplier,
                     p.output_shift, p.output_offset,
                     p.quantized_activation_min, p.quantized_activation_max};
  // The engine squares an 18-bit difference: |scaled input| must stay below
  // 2^16, which holds for (offset + value) << left_shift with left_shift <= 7.
  const bool map_ok = p.left_shift >= 0 && p.left_shift <= 7;
  return Binary("SQUARED_DIFFERENCE", shape1, input1, shape2, input2,
                output_shape, output, [=](int8_t x, int8_t y) -> int8_t {
                  const int32_t diff = t1[uint8_t(x)] - t2[uint8_t(y)];
                  return requant(diff * diff);
                }, map_ok ? &map : nullptr);
}

namespace {
// The float tail of reference_ops::QuantizedMeanOrSum for one output, as a
// function of the row sum. Kept in one place so the table below and the
// fallback evaluate exactly the same expression.
int8_t MeanOfSum(int32_t sum, size_t num_elements_in_axis, float scale,
                 float bias, int32_t output_zero_point) {
  float float_mean = static_cast<float>(sum) /
                     static_cast<float>(num_elements_in_axis);
  float result = tflite::TfLiteMin(
      tflite::TfLiteRound(float_mean * scale + bias) + output_zero_point,
      static_cast<float>(std::numeric_limits<int8_t>::max()));
  result = tflite::TfLiteMax(
      result, static_cast<float>(std::numeric_limits<int8_t>::min()));
  return static_cast<int8_t>(result);
}

// For a positive scale MeanOfSum is non-decreasing in the sum (each step is
// monotone), so it is fully described by where it steps up: threshold[v + 128]
// is the smallest sum whose result is at least v. Built once per MEAN op in
// Prepare (not timed), with exact evaluations of MeanOfSum only.
struct MeanTable {
  int32_t n, output_zero_point;
  uint32_t scale_bits, bias_bits;
  int32_t threshold[256];
};
const int kMeanTables = 48;
MeanTable mean_tables[kMeanTables];
BERT_ZEROED int mean_table_count;

uint32_t FloatBits(float f) {
  uint32_t u;
  memcpy(&u, &f, 4);
  return u;
}

const MeanTable* FindMeanTable(int n, float scale, float bias, int32_t zp) {
  for (int i = 0; i < mean_table_count; ++i) {
    const MeanTable& t = mean_tables[i];
    if (t.n == n && t.output_zero_point == zp &&
        t.scale_bits == FloatBits(scale) && t.bias_bits == FloatBits(bias)) {
      return &t;
    }
  }
  return nullptr;
}

void BuildMeanTable(int n, float scale, float bias, int32_t zp) {
  if (n < 1 || n > (1 << 20) || !(scale > 0.0f) ||
      mean_table_count == kMeanTables || FindMeanTable(n, scale, bias, zp)) {
    return;
  }
  MeanTable& t = mean_tables[mean_table_count];
  const int32_t low = -128 * n, high = 127 * n;  // every possible row sum
  const auto f = [&](int32_t sum) {
    return int(MeanOfSum(sum, size_t(n), scale, bias, zp));
  };
  int32_t previous = low;
  t.threshold[0] = low;  // every sum gives at least -128
  for (int v = -127; v <= 127; ++v) {
    // Smallest sum in [previous, high + 1] with f(sum) >= v (high + 1: none).
    // Start from the linear estimate and gallop to a bracket, then bisect.
    const float target = (float(v) - 0.5f - float(zp) - bias) / scale * float(n);
    int32_t guess = target < float(previous) ? previous
                    : target > float(high) ? high
                    : int32_t(target);
    int32_t below = previous - 1, above = high + 1;  // f(below) < v <= f(above)
    if (f(guess) >= v) {
      above = guess;
      for (int32_t step = 1; above > previous; step *= 2) {
        const int32_t probe = above - step < previous ? previous : above - step;
        if (f(probe) >= v) above = probe;
        else { below = probe; break; }
      }
    } else {
      below = guess;
      for (int32_t step = 1; below < high; step *= 2) {
        const int32_t probe = below + step > high ? high : below + step;
        if (f(probe) < v) below = probe;
        else { above = probe; break; }
      }
    }
    while (above - below > 1) {
      const int32_t mid = below + (above - below) / 2;
      if (f(mid) >= v) above = mid;
      else below = mid;
    }
    t.threshold[v + 128] = above;
    previous = above > high ? high : above;
  }
  t.n = n;
  t.output_zero_point = zp;
  t.scale_bits = FloatBits(scale);
  t.bias_bits = FloatBits(bias);
  ++mean_table_count;
}

inline int8_t MeanFromTable(const MeanTable& t, int32_t sum) {
  // Largest v with threshold[v + 128] <= sum.
  int lo = 0, hi = 255;
  while (lo < hi) {
    const int mid = (lo + hi + 1) / 2;
    if (t.threshold[mid] <= sum) lo = mid;
    else hi = mid - 1;
  }
  return int8_t(lo - 128);
}
}  // namespace

void PrepareMean(int32_t input_zero_point, float input_scale,
                 int32_t output_zero_point, float output_scale, int n) {
  if (input_zero_point == output_zero_point && input_scale == output_scale) {
    return;  // integer path, no table needed
  }
  const float scale = input_scale / output_scale;
  const float bias = -input_zero_point * scale;
  BuildMeanTable(n, scale, bias, output_zero_point);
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
  Trace('m');
  const int active_rows = PlanRows(rows);
  const bool recorded = row_sums.tensor == input && row_sums.cols == cols &&
                        row_sums.rows >= active_rows;
  const MeanTable* table =
      same_quantization ? nullptr
                        : FindMeanTable(cols, scale, bias, output_zero_point);
  if (table != nullptr) {
    for (int r = 0; r < active_rows; ++r) {
      const int32_t sum =
          recorded ? row_sums.sums[r] : SumBytes(input + r * cols, cols);
      output[r] = MeanFromTable(*table, sum);
    }
    InvalidateRowSums();
    for (int r = active_rows; r < rows; ++r) output[r] = output[0];
    return Done("MEAN", output, rows);
  }
  // The float path below is monotone in the sum (for a positive scale), so
  // two sums with the same result bound an interval with that result.
  struct Interval { int32_t low, high; int8_t value; bool valid; };
  const int kIntervals = 4;
  Interval intervals[kIntervals] = {};
  int next_interval = 0;
  const bool monotone = scale > 0.0f;
  for (int r = 0; r < active_rows; ++r) {
    const int32_t sum =
        recorded ? row_sums.sums[r] : SumBytes(input + r * cols, cols);
    if (!same_quantization && monotone) {
      int hit = -1;
      for (int i = 0; i < kIntervals; ++i) {
        if (intervals[i].valid && sum >= intervals[i].low &&
            sum <= intervals[i].high) {
          hit = i;
          break;
        }
      }
      if (hit >= 0) {
        output[r] = intervals[hit].value;
        continue;
      }
    }
    if (same_quantization) {
      output[r] = static_cast<int8_t>(
          sum / static_cast<int32_t>(num_elements_in_axis));
    } else {
      output[r] = MeanOfSum(sum, num_elements_in_axis, scale, bias,
                            output_zero_point);
      if (monotone) {
        int slot = -1;
        for (int i = 0; i < kIntervals; ++i) {
          if (intervals[i].valid && intervals[i].value == output[r]) slot = i;
        }
        if (slot >= 0) {
          if (sum < intervals[slot].low) intervals[slot].low = sum;
          if (sum > intervals[slot].high) intervals[slot].high = sum;
        } else {
          intervals[next_interval] = {sum, sum, output[r], true};
          next_interval = (next_interval + 1) % kIntervals;
        }
      }
    }
  }
  InvalidateRowSums();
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

  Trace('s');
  InvalidateRowSums();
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
  static BERT_ZEROED bool cached;
  static BERT_ZEROED int32_t cached_multiplier, cached_shift;
  static BERT_ZEROED int cached_diff_min;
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

  int first_computed = -1, last_computed = -1;
  // Rows whose scores are all equal (saturated attention has many) share one
  // result whatever the value is, since only (max - input) matters.
  bool have_flat = false;
  int8_t flat = 0;
  for (int i = 0; i < active_rows; ++i) {
    const int8_t* in = input + i * depth;
    int8_t* out = output + i * depth;
    const bool is_flat = AllEqual(in, depth);
    if (is_flat && have_flat) {
      FillBytes(out, flat, depth);
      continue;
    }
    // Attention rows repeat a lot: reuse the result of an identical row.
    int same = -1;
    if (last_computed >= 0 &&
        memcmp(in, input + last_computed * depth, depth) == 0) {
      same = last_computed;
    } else if (first_computed >= 0 && first_computed != last_computed &&
               memcmp(in, input + first_computed * depth, depth) == 0) {
      same = first_computed;
    }
    if (same >= 0) {
      memcpy(out, output + same * depth, depth);
      continue;
    }
    if (first_computed < 0) first_computed = i;
    last_computed = i;
    int32_t max_in_row = -128;
    for (int c = 0; c < depth && max_in_row != 127; ++c) {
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
    // Within a row the result depends on the input value only, and a row has
    // few distinct values: compute each once. Entries are (row stamp << 8) |
    // result byte; stamps start at 1, so zeroed entries never match.
    static uint32_t row_results[256];
    static BERT_ZEROED uint32_t row_stamp;
    if (++row_stamp == (1u << 24)) {
      memset(row_results, 0, sizeof(row_results));
      row_stamp = 1;
    }
    const uint32_t stamp = row_stamp;
#pragma GCC unroll 4
    for (int c = 0; c < depth; ++c) {
      const int d = max_in_row - in[c];
      uint32_t entry = row_results[d];
      if (__builtin_expect((entry >> 8) != stamp, 0)) {
        const int64_t product = int64_t(shifted_scale) * exp_q0[d] + rounding;
        const int32_t shifted = (int32_t(product >> 32) >> high_shift) - 128;
        entry = (stamp << 8) | uint8_t(shifted > 127 ? 127 : shifted);
        row_results[d] = entry;
      }
      out[c] = int8_t(entry);
    }
    if (is_flat) {
      have_flat = true;
      flat = out[0];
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

void InvalidateRowSums() { row_sums.tensor = nullptr; }

void TransposeLastTwo(const tflite::RuntimeShape& input_shape,
                      const int8_t* input, int8_t* output) {
#if defined(__riscv)
  uint32_t start;
  __asm__ volatile("csrr %0, mcycle" : "=r"(start));
#endif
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
#if defined(__riscv)
  uint32_t end;
  __asm__ volatile("csrr %0, mcycle" : "=r"(end));
  RecordCpuTranspose(end - start);
#endif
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
