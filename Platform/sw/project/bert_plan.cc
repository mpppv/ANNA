#include "bert_plan.h"

#include <stdio.h>
#include <string.h>

#include "bert_accel.h"

namespace bert {
Plan g_plan;

namespace {
const int kFcPerLayer = 6;
enum Role { kQuery, kKey, kValue, kAttentionOutput, kFfnIn, kFfnOut };

void ResetInference() {
  Plan& p = g_plan;
  p.fc_index = p.matmuls = 0;
  p.dead_scores = p.row_valid = p.uniform = p.identical_rows = p.tail = false;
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
  }
  if (p.dead_scores && (role == kQuery || role == kKey)) return;

  int compute = rows;
  bool replicate = false;
  if (role >= kAttentionOutput) {
    if (p.tail) {
      compute = 1;
    } else if (role == kAttentionOutput && p.identical_rows) {
      compute = 1;
      replicate = true;
    }
  }
  Matrix(params, compute, cols, depth, x, w, bias, y, cols);
  if (replicate) {
    for (int r = 1; r < rows; ++r) memcpy(y + r * cols, y, cols);
  }
  if (role == kAttentionOutput) p.identical_rows = false;
  if (role == kFfnOut && layer == p.layers - 1) ResetInference();
}

int PlanBatchMatMul(int rows, int cols, int depth) {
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
  (void)cols;
  return mode;
}

void PlanUniformMatMul(const tflite::FullyConnectedParams& params, int rows,
                       int cols, int depth, const int8_t* b, int8_t* c) {
  // Every row of the left operand equals g_plan.row, so every output row is
  // the same: compute one and copy it (the tail only reads row 0).
  Matrix(params, 1, cols, depth, g_plan.row, b, nullptr, c, cols);
  if (!g_plan.tail) {
    for (int r = 1; r < rows; ++r) memcpy(c + r * cols, c, cols);
  }
}
}  // namespace bert
