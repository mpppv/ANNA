#ifndef AAML_BERT_OPS_H_
#define AAML_BERT_OPS_H_

#include <stdint.h>
#include "tensorflow/lite/c/common.h"
#include "tensorflow/lite/kernels/internal/types.h"

// Bit-exact CPU fast paths for the int8 element-wise kernels that dominate
// BERT once the matrix products run on the NPU. Every function returns false
// when it does not handle the given shapes/parameters; the caller must then
// run the TFLM reference kernel.
//
// Build flags:
//   -DBERT_REFERENCE_OPS  disable all fast paths (reference kernels only)
//   -DBERT_VERIFY_FAST    run fast + reference for every call and compare
namespace bert {
bool FastAdd(const tflite::ArithmeticParams& params,
             const tflite::RuntimeShape& shape1, const int8_t* input1,
             const tflite::RuntimeShape& shape2, const int8_t* input2,
             const tflite::RuntimeShape& output_shape, int8_t* output);
bool FastSub(const tflite::ArithmeticParams& params,
             const tflite::RuntimeShape& shape1, const int8_t* input1,
             const tflite::RuntimeShape& shape2, const int8_t* input2,
             const tflite::RuntimeShape& output_shape, int8_t* output);
bool FastMul(const tflite::ArithmeticParams& params,
             const tflite::RuntimeShape& shape1, const int8_t* input1,
             const tflite::RuntimeShape& shape2, const int8_t* input2,
             const tflite::RuntimeShape& output_shape, int8_t* output);
bool FastSquaredDifference(const tflite::ArithmeticParams& params,
                           const tflite::RuntimeShape& shape1,
                           const int8_t* input1,
                           const tflite::RuntimeShape& shape2,
                           const int8_t* input2,
                           const tflite::RuntimeShape& output_shape,
                           int8_t* output);
// Mean over the last axis only.
bool FastMean(const int8_t* input, const int* input_dims, int input_num_dims,
              const int* axis, int num_axis, int32_t input_zero_point,
              float input_scale, int32_t output_zero_point, float output_scale,
              int8_t* output);
// Prepare-time: builds the lookup that replaces MEAN's float arithmetic for
// one (quantization, row length) combination. n = elements averaged per row.
void PrepareMean(int32_t input_zero_point, float input_scale,
                 int32_t output_zero_point, float output_scale, int n);
bool FastSoftmax(const tflite::SoftmaxParams& params,
                 const tflite::RuntimeShape& input_shape, const int8_t* input,
                 const tflite::RuntimeShape& output_shape, int8_t* output);

// The NPU reports the sum of every row it produces, which is exactly what a
// MEAN over that tensor needs. Any other op in between must drop them.
void InvalidateRowSums();

// output[..., c, r] = input[..., r, c] (BATCH_MATMUL's operand transpose).
void TransposeLastTwo(const tflite::RuntimeShape& input_shape,
                      const int8_t* input, int8_t* output);

// Prepare-time hook of MUL: lets the plan (bert_plan.h) know about attention
// score scalings whose result does not depend on the scores.
void PrepareMul(const TfLiteTensor* input1, const TfLiteTensor* input2,
                const TfLiteTensor* output, int32_t output_multiplier,
                int output_shift, int32_t input1_zero_point,
                int32_t input2_zero_point, int32_t output_zero_point,
                int32_t activation_min, int32_t activation_max);

// Called by the kernels after a reference run; compares it with the stashed
// fast-path result in verify mode and does nothing otherwise. Kept out of line
// because TFLM sources are compiled without the application's -D flags.
void VerifyFast(const int8_t* reference_output);
void ResetOpMetrics();
void PrintOpMetrics();
}  // namespace bert
#endif
