#!/bin/bash
# RTL regression of NPU.v against the Python reference model.
#   run_sim.sh [seeds...]      (default: 1 2 3)
cd "$(dirname "$0")"
OUT=../../build/sim
mkdir -p $OUT
iverilog -g2012 -o $OUT/tb_npu tb_npu.v ../srcs/NPU.v ../srcs/bert_*.v || exit 1
status=0
for seed in ${@:-1 2 3}; do
  python3 gen_vectors.py gen $OUT $seed > /dev/null || exit 1
  for latency in 6 60; do
    result=$(vvp -n $OUT/tb_npu +dir=$OUT +seed=$seed +latency=$latency 2>&1 | grep -E 'ERROR|DONE')
    check=$(python3 gen_vectors.py check $OUT)
    echo "seed $seed latency<=$latency: $result | $check"
    echo "$result" | grep -q 'errors=0' && echo "$check" | grep -q 'differing: 0' || status=1
  done
done
exit $status
