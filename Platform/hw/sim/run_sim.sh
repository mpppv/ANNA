#!/bin/bash
# RTL regression of NPU.v against the Python reference model.
#   run_sim.sh [seeds...]      (default: 1 2 3)   -- seeds run in parallel
cd "$(dirname "$0")"
OUT=../../build/sim
mkdir -p $OUT
iverilog -g2012 -o $OUT/tb_npu tb_npu.v ../srcs/NPU.v ../srcs/bert_*.v || exit 1
one() {
  seed=$1; dir=$OUT/seed_$seed; status=0
  mkdir -p $dir
  python3 gen_vectors.py gen $dir $seed > /dev/null || { echo "seed $seed: generator failed"; return 1; }
  for latency in 6 60; do
    result=$(vvp -n $OUT/tb_npu +dir=$dir +seed=$seed +latency=$latency 2>&1 | grep -E 'ERROR|DONE')
    check=$(python3 gen_vectors.py check $dir)
    echo "seed $seed latency<=$latency: $result | $check"
    { echo "$result" | grep -q 'errors=0' && echo "$check" | grep -q 'differing: 0'; } || status=1
  done
  return $status
}
export -f one; export OUT
printf '%s\n' ${@:-1 2 3} | xargs -P "${JOBS:-4}" -I{} bash -c 'one {}'
