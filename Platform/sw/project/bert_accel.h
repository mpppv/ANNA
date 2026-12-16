#ifndef AAML_BERT_ACCEL_H_
#define AAML_BERT_ACCEL_H_

#include <stdint.h>
#include "tensorflow/lite/kernels/internal/types.h"

namespace bert {
bool Enabled();
// c[m * c_stride + n] = requant(sum_k (a[m][k] + in_off) * (b[n][k] + w_off) + bias[n])
void Matrix(const tflite::FullyConnectedParams& params, int rows, int cols,
            int depth, const int8_t* a, const int8_t* b, const int32_t* bias,
            int8_t* c, int c_stride);
bool TransposeHeads(int outer, int middle, int inner, int bytes,
                    const int8_t* src, int8_t* dst);
void ResetMetrics();
void PrintMetrics();
void RecordFc();
void RecordBmm();
}  // namespace bert
#endif
