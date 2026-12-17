#!/bin/bash
# Differential test in the emulator: for each seed, generate five synthetic
# inputs (random token ids; masks of length 1, 125, random 2-124, random
# 40-110 with padded ids, and one random non-prefix mask) and check that the
# default build prints exactly the same outputs as a build of the TFLM
# reference kernels without shortcuts (-DBERT_REFERENCE_OPS).
#   diff_test.sh 1 2 3
# Leaves build/sw holding a test build: run `make sw_build` afterwards.
cd "$(dirname "$0")/.."
TB=../build/test_tb
mkdir -p $TB ../build/tools
gcc -O2 -o ../build/tools/rvemu tools/rvemu.c || exit 1
cp models/bert_stream_fe_profile.cc $TB/
status=0
for seed in "$@"; do
  python3 tools/gen_testbench.py "$seed" > $TB/public_testbench.h
  for variant in default reference; do
    flags=""; [ $variant = reference ] && flags="-DBERT_REFERENCE_OPS"
    make -j"$(nproc)" all MODEL_PROFILE_DIR=$TB APP_DEFINES="$flags" > $TB/build.log 2>&1 ||
      { echo "BUILD FAILED"; tail -5 $TB/build.log; exit 1; }
    ../build/tools/rvemu ../build/sw/main.bin t 2>/dev/null | tr -d '\r' |
      grep -a -E 'Output\[|BERT plan|Invoke failed' | sed 's/, Golden.*//' > $TB/out_${seed}_$variant.txt
  done
  if cmp -s $TB/out_${seed}_default.txt $TB/out_${seed}_reference.txt &&
     [ "$(wc -l < $TB/out_${seed}_default.txt)" = 10 ]; then
    echo "seed $seed: MATCH"
  else
    echo "seed $seed: MISMATCH"; status=1
    paste $TB/out_${seed}_default.txt $TB/out_${seed}_reference.txt
  fi
done
exit $status
