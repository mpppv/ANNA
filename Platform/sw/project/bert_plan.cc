#include "bert_plan.h"

#include <stdio.h>
#include <string.h>

#include "bert_accel.h"
#include "bert_ops.h"
#include "tensorflow/lite/kernels/internal/common.h"

namespace bert {
Plan g_plan;

namespace {
const int kMaxValueCols = 1024;
int32_t value_sums[kMaxValueCols];

// sums[c] = sum over rows of data[r][c]. Works a cache line (8 words) wide:
// flipping the sign bits makes the bytes unsigned, and even/odd bytes add up
// in 16-bit lanes, which hold 257 rows of 255.
bool SumColumns(const int8_t* data, int rows, int cols, int32_t* sums) {
  if (rows > 256 || cols > kMaxValueCols || cols % 32 != 0 ||
      (reinterpret_cast<uintptr_t>(data) & 3) != 0) {
    return false;
  }
  typedef uint32_t __attribute__((may_alias)) Word;
  const uint32_t kLanes = 0x00ff00ffu;
  const int step = cols / 4;
  for (int c = 0; c < cols; c += 32) {
    const Word* p = reinterpret_cast<const Word*>(data + c);
    uint32_t e0 = 0, e1 = 0, e2 = 0, e3 = 0, e4 = 0, e5 = 0, e6 = 0, e7 = 0;
    uint32_t o0 = 0, o1 = 0, o2 = 0, o3 = 0, o4 = 0, o5 = 0, o6 = 0, o7 = 0;
    for (int r = 0; r < rows; ++r, p += step) {
      uint32_t v;
#define BERT_ADD_WORD(i)          \
  v = p[i] ^ 0x80808080u;         \
  e##i += v & kLanes;             \
  o##i += (v >> 8) & kLanes;
      BERT_ADD_WORD(0) BERT_ADD_WORD(1) BERT_ADD_WORD(2) BERT_ADD_WORD(3)
      BERT_ADD_WORD(4) BERT_ADD_WORD(5) BERT_ADD_WORD(6) BERT_ADD_WORD(7)
#undef BERT_ADD_WORD
    }
    const uint32_t even[8] = {e0, e1, e2, e3, e4, e5, e6, e7};
    const uint32_t odd[8] = {o0, o1, o2, o3, o4, o5, o6, o7};
    const int32_t bias = 128 * rows;
    for (int w = 0; w < 8; ++w) {
      int32_t* s = sums + c + 4 * w;
      s[0] = int32_t(even[w] & 0xffff) - bias;
      s[1] = int32_t(odd[w] & 0xffff) - bias;
      s[2] = int32_t(even[w] >> 16) - bias;
      s[3] = int32_t(odd[w] >> 16) - bias;
    }
  }
  return true;
}

bool RowIsConstant(const int8_t* row, int n) {
  for (int i = 1; i < n; ++i) {
    if (row[i] != row[0]) return false;
  }
  return true;
}

const int kFcPerLayer = 6;
enum Role { kQuery, kKey, kValue, kAttentionOutput, kFfnIn, kFfnOut };

void ResetInference() {
  Plan& p = g_plan;
  p.fc_index = p.matmuls = 0;
  p.dead_scores = p.row_valid = p.uniform = p.identical_rows = p.tail = false;
  p.shared_row = nullptr;
  p.value_summed = p.one_row = false;
}
}  // namespace

bool PlanEnabled() {
#if defined(BERT_NO_SHORTCUTS) || defined(BERT_REFERENCE_OPS) || \
    defined(BERT_VERIFY_FAST)
  return false;
#else
  return Enabled();
#endif
}

void PlanFatal(const char* what) {
  printf("BERT plan: %s\n", what);
  __builtin_trap();
}

bool PlanIsScores(const tflite::RuntimeShape& shape) {
  const int t = g_plan.sequence;
  return t > 0 && shape.DimensionsCount() == 4 && shape.Dims(0) == 1 &&
         shape.Dims(2) == t && shape.Dims(3) == t;
}

bool PlanScoresDead() { return PlanEnabled() && g_plan.dead_scores; }

bool PlanValueDead() {
  return PlanEnabled() && g_plan.value_summed && !g_plan.one_row;
}

bool PlanOneRow(int rows) {
  return PlanEnabled() && g_plan.one_row && rows == g_plan.sequence;
}

size_t PlanReshapeBytes(size_t bytes) {
  const Plan& p = g_plan;
  if (!PlanEnabled() || !p.one_row || bytes % size_t(p.sequence) != 0) {
    return bytes;
  }
  return bytes / p.sequence;
}

bool PlanIsDead(const void* tensor) {
  const Plan& p = g_plan;
  if (tensor == nullptr) return false;
  if (PlanValueDead() && tensor == p.value_output) return true;
  return PlanScoresDead() &&
         (tensor == p.dead_outputs[0] || tensor == p.dead_outputs[1]);
}

int PlanRows(int rows) {
  return g_plan.tail && rows == g_plan.sequence ? 1 : rows;
}

void PlanPrepareScale(int sequence, bool constant) {
  Plan& p = g_plan;
  if (p.used) {  // a new interpreter is being prepared
    memset(&p, 0, sizeof(p));
  }
  if (sequence < 1 || sequence > Plan::kMaxSequence ||
      p.layers >= Plan::kMaxLayers ||
      (p.sequence != 0 && p.sequence != sequence)) {
    // Not the model this plan understands: never shortcut anything.
    p.sequence = -1;
    return;
  }
  if (p.sequence < 0) return;
  p.sequence = sequence;
  p.constant[p.layers++] = constant;
}

void PlanFullyConnected(const tflite::FullyConnectedParams& params, int rows,
                        int cols, int depth, const int8_t* x, const int8_t* w,
                        const int32_t* bias, int8_t* y) {
  InvalidateRowSums();
  Trace('F');
  Plan& p = g_plan;
  if (!PlanEnabled() || p.sequence <= 0 || rows != p.sequence) {
    Matrix(params, rows, cols, depth, x, w, bias, y, cols);
    return;
  }
  p.used = true;
  const int layer = p.fc_index / kFcPerLayer;
  const int role = p.fc_index % kFcPerLayer;
  ++p.fc_index;
  const bool constant = layer < p.layers && p.constant[layer];
  if (role == kQuery) {
    p.matmuls = 0;
    p.row_valid = p.uniform = p.identical_rows = false;
    p.dead_scores = constant;
    p.dead_outputs[0] = p.dead_outputs[1] = nullptr;
    p.layer_input = nullptr;
    p.value_summed = false;
  }
  if (role == kAttentionOutput) p.value_summed = p.one_row = false;
  if (p.dead_scores && (role == kQuery || role == kKey)) {
    p.dead_outputs[role] = y;  // never read: the RESHAPE copying it is skipped
    return;
  }
  // Q, K and V read the same input; pack it once.
  if ((role == kKey || role == kValue) && x == p.layer_input) {
    ReusePackedInput();
  }
  if (role <= kValue) p.layer_input = x;

  int compute = rows;
  p.shared_row = nullptr;
  if (role >= kAttentionOutput) {
    if (p.tail) {
      compute = 1;
    } else if (role == kAttentionOutput && p.identical_rows) {
      // Every input row is the same, so every output row is: store one and
      // let the residual ADD that follows read it as a shared vector.
      compute = 1;
      p.shared_row = y;
    }
  }
  // The FFN's first projection feeds only its second one, so its result can
  // stay inside the NPU's memory layout.
  if (role != kFfnIn ||
      !MatrixToPanels(params, compute, cols, depth, x, w, bias, y)) {
    Matrix(params, compute, cols, depth, x, w, bias, y, cols);
  }
  if (role == kAttentionOutput) p.identical_rows = false;
  if (role == kValue && p.uniform && RowIsConstant(p.row, p.sequence) &&
      SumColumns(y, rows, cols, value_sums)) {
    p.value_summed = true;
    p.value_output = y;
    p.value_cols = cols;
    p.value_next = 0;
  }
  if (role == kFfnOut && layer == p.layers - 1) ResetInference();
}

int PlanBatchMatMul(int rows, int cols, int depth) {
  InvalidateRowSums();
  Trace('B');
  Plan& p = g_plan;
  if (!PlanEnabled() || p.sequence <= 0 || rows != p.sequence) return 0;
  const int layer = (p.fc_index - 1) / kFcPerLayer;
  const bool second = ++p.matmuls == 2;
  if (p.dead_scores) return 1;
  int mode = 0;
  if (p.uniform) {
    if (depth != p.sequence) PlanFatal("unexpected P.V depth");
    p.uniform = false;
    p.identical_rows = true;
    mode = 2;
  }
  if (second && layer == p.layers - 1) p.tail = true;
  if (second) p.one_row = p.identical_rows || p.tail;
  (void)cols;
  return mode;
}

void PlanUniformMatMul(const tflite::FullyConnectedParams& params, int rows,
                       int cols, int depth, const int8_t* b, int8_t* c) {
  // Every row of the left operand equals g_plan.row, so every output row is
  // the same. Only row 0 is computed: the attention output projection that
  // consumes this (through the head transpose) reads a single row.
  (void)rows;
  Plan& p = g_plan;
  if (p.value_summed) {
    // sum_k (P + in_off) * (V[k][j] + w_off) with every P equal. The heads
    // come in order, each with its own block of V's columns.
    if (p.value_next + cols > p.value_cols) PlanFatal("P.V has more columns than V");
    const int32_t* sums = value_sums + p.value_next;
    p.value_next += cols;
    const int32_t factor = p.row[0] + params.input_offset;
    for (int j = 0; j < cols; ++j) {
      int32_t v = tflite::MultiplyByQuantizedMultiplier(
                      factor * (sums[j] + depth * params.weights_offset),
                      params.output_multiplier, params.output_shift) +
                  params.output_offset;
      if (v < params.quantized_activation_min) v = params.quantized_activation_min;
      if (v > params.quantized_activation_max) v = params.quantized_activation_max;
      c[j] = int8_t(v);
    }
    return;
  }
  Matrix(params, 1, cols, depth, g_plan.row, b, nullptr, c, cols);
}
}  // namespace bert
