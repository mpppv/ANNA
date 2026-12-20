#ifndef AAML_BERT_PLAN_H_
#define AAML_BERT_PLAN_H_

#include <stddef.h>
#include <stdint.h>
#include "tensorflow/lite/kernels/internal/types.h"

// Input-independent shortcuts through the encoder. Everything here is decided
// from the model's constants and graph structure, never from input values, so
// every input takes exactly the same path.
//
// 1. Constant attention. In some layers the scalar MUL that rescales the
//    attention scores maps all 256 int8 inputs to one value (found at Prepare
//    time by evaluating the op for every input). The scores are then never
//    read: the Q and K projections, their transposes and Q.K^T are skipped,
//    the mask/bias ADDs and the SOFTMAX are evaluated for one row, and since
//    every query row and head sees the same probabilities, P.V is computed for
//    one row and copied.
// 2. Tail. After the last layer's attention only token 0 is read (the graph
//    slices [CLS] for the pooler), so the remaining row-wise ops process one
//    row.
//
// The kernels are told which encoder op they are by counting the
// FULLY_CONNECTED ops whose batch size is the sequence length: six per layer,
// in graph order Q, K, V, attention output, FFN in, FFN out.
//
// -DBERT_NO_SHORTCUTS disables all of it.
namespace bert {
struct Plan {
  enum { kMaxLayers = 32, kMaxSequence = 512 };
  // Prepare time.
  int sequence;                    // tokens per input; 0 until a layer is seen
  int layers;                      // attention score MULs seen so far
  bool constant[kMaxLayers];       // the layer's scores are a constant
  bool used;                       // an inference ran since the last Prepare
  // Eval time.
  int fc_index;                    // sequence-batched FULLY_CONNECTED ops so far
  int matmuls;                     // BATCH_MATMUL ops so far in this layer
  bool dead_scores;                // constant layer, before its SOFTMAX
  bool row_valid;                  // row[] holds the attention row so far
  bool uniform;                    // SOFTMAX done: row[] is every probability row
  bool identical_rows;             // attention output rows are all the same
  bool tail;                       // only token 0 is still needed
  // Tensor whose rows are all equal; only its first row is stored. The next
  // element-wise op reads it as one vector shared by every row.
  const int8_t* shared_row;
  // Outputs of the skipped Q and K projections of a constant layer.
  const int8_t* dead_outputs[2];
  // Input of this layer's Q/K/V projections, for packing it once.
  const int8_t* layer_input;
  // Uniform probabilities (every entry of row[] equal): P.V is the constant
  // times the column sums of V, which are taken right after the V projection.
  // Nothing then reads V itself, its RESHAPE or its TRANSPOSE.
  bool value_summed;
  const int8_t* value_output;      // the V projection's output
  int value_cols, value_next;      // columns summed / consumed so far
  // Between P.V and the attention output projection, when only row 0 of the
  // attention result is read (all rows equal, or the tail).
  bool one_row;
  int8_t row[kMaxSequence];
};
extern Plan g_plan;

bool PlanEnabled();
// Shape of the per-head attention score tensors: [1, heads, sequence, sequence].
bool PlanIsScores(const tflite::RuntimeShape& shape);
// Rows a row-wise op over `rows` token rows has to compute.
int PlanRows(int rows);

// Prepare-time: one call per scalar-scaled score tensor, in graph order.
void PlanPrepareScale(int sequence, bool constant);

// FULLY_CONNECTED through the NPU, with the plan applied.
void PlanFullyConnected(const tflite::FullyConnectedParams& params, int rows,
                        int cols, int depth, const int8_t* x, const int8_t* w,
                        const int32_t* bias, int8_t* y);
// BATCH_MATMUL: 0 = compute normally, 1 = skip (result is never read),
// 2 = uniform probabilities (call PlanUniformMatMul for every batch).
int PlanBatchMatMul(int rows, int cols, int depth);
void PlanUniformMatMul(const tflite::FullyConnectedParams& params, int rows,
                       int cols, int depth, const int8_t* b, int8_t* c);
// True for the output of a skipped Q/K projection, which nobody reads.
bool PlanIsDead(const void* tensor);

// True between a constant layer's Q projection and its SOFTMAX: the one
// BATCH_MATMUL in that window (Q.K^T) is skipped, so its operands need no
// preparation.
bool PlanScoresDead();
// True while V has been replaced by its column sums: BATCH_MATMUL's operand
// transpose and the head TRANSPOSE of V are not needed.
bool PlanValueDead();
// True when only the first of `rows` token rows will be read (see one_row).
bool PlanOneRow(int rows);
// Bytes of a RESHAPE copy that will be read.
size_t PlanReshapeBytes(size_t bytes);

[[noreturn]] void PlanFatal(const char* what);
}  // namespace bert
#endif
