#!/bin/bash
# Randomized bit-exactness test of project/bert_ops.cc against the TFLM
# reference kernels, built for the host. Needs a completed `make sw_build`
# (it compiles against the patched TFLM tree in build/sw/src).
set -e
cd "$(dirname "$0")"
SRC=../../build/sw/src
OUT=../../build/tools
mkdir -p "$OUT"
g++ -O2 -std=c++14 -fpermissive -w -I../project -I$SRC -I$SRC/third_party/gemmlowp \
    -I$SRC/third_party/flatbuffers/include -I$SRC/third_party/ruy \
    test_ops.cc ../project/bert_ops.cc ../project/bert_plan.cc $SRC/tensorflow/lite/kernels/internal/quantization_util.cc \
    -o "$OUT/test_ops"
"$OUT/test_ops" "${1:-5000}"
