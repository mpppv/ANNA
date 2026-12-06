#ifndef AAML_BERT_ACCEL_H_
#define AAML_BERT_ACCEL_H_

#include <stdint.h>
#include "tensorflow/lite/kernels/internal/types.h"

namespace bert {
bool Enabled();
void Matrix(const tflite::FullyConnectedParams& params, int rows, int cols,
            int depth, const int8_t* a, const int8_t* b, const int32_t* bias,
            int8_t* c);
bool TransposeHeads(int outer, int middle, int inner, int bytes,
                    const int8_t* src, int8_t* dst);
void ResetMetrics();
void PrintMetrics();
void RecordFc();
void RecordBmm();
}  // namespace bert
#endif
