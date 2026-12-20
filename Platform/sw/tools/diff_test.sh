#!/bin/bash
# Differential test in the emulator: for each seed, generate five synthetic
# inputs (random token ids; masks of length 1, 125, random 2-124, random
# 40-110 with padded ids, and one random non-prefix mask) and check that the
# default build prints exactly the same outputs as a build of the TFLM
# reference kernels without shortcuts (-DBERT_REFERENCE_OPS).
#   diff_test.sh 1 2 3
# Uses its own build directories (build/sw_diff_*); build/sw is left alone.
# Do not edit the sources while it runs: every seed rebuilds the application.
cd "$(dirname "$0")/.."
B=$(realpath ../build)
TB=$B/test_tb
mkdir -p $TB $B/tools
gcc -O2 -o $B/tools/rvemu_diff tools/rvemu.c || exit 1
cp models/bert_stream_fe_profile.cc $TB/
jobs=$(( ($(nproc) + 1) / 2 ))

run_variant() {  # name flags seed
  make -j$jobs all BUILD_DIR=$B/sw_diff_$1 MODEL_PROFILE_DIR=$TB APP_DEFINES="$2" \
      > $TB/build_$1.log 2>&1 || { echo "BUILD FAILED ($1)"; tail -5 $TB/build_$1.log; return 1; }
  $B/tools/rvemu_diff $B/sw_diff_$1/main.bin t 2>/dev/null | tr -d '\r' |
    grep -a -E 'Output\[|BERT plan|Invoke failed' | sed 's/, Golden.*//' > $TB/out_$3_$1.txt
}

status=0
for seed in "$@"; do
  python3 tools/gen_testbench.py "$seed" > $TB/public_testbench.h
  run_variant default "" $seed & first=$!
  run_variant reference "-DBERT_REFERENCE_OPS" $seed & second=$!
  wait $first && wait $second || exit 1
  if cmp -s $TB/out_${seed}_default.txt $TB/out_${seed}_reference.txt &&
     [ "$(wc -l < $TB/out_${seed}_default.txt)" = 10 ]; then
    echo "seed $seed: MATCH"
  else
    echo "seed $seed: MISMATCH"; status=1
    paste $TB/out_${seed}_default.txt $TB/out_${seed}_reference.txt
  fi
done
exit $status
