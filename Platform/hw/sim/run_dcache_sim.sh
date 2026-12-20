#!/bin/bash
# Unit test of the CPU's data cache (tb_dcache.v).  run_dcache_sim.sh [seeds...]
# DCACHE=<file> tests another version of dcache_pro.v.
cd "$(dirname "$0")"
I=../srcs/sources_1/imports
OUT=../../build/sim; mkdir -p $OUT
EXE=$(mktemp $OUT/tb_dcache.XXXX)
iverilog -g2012 -o $EXE tb_dcache.v ${DCACHE:-$I/dcache_pro.v} $I/way_32Bx512.v $I/lru_1b.v \
  $I/DistributedRAM.v $I/tag_block18b.v $I/data_block32B.v $I/SDPBRAM.v $I/SDPBRAMD.v || exit 1
export EXE PLUSARGS
printf '%s\n' ${@:-1 2 3 4} | xargs -P 4 -I{} sh -c \
  'vvp -n $EXE +seed={} $PLUSARGS > $EXE.{}; sed "s/^/seed {}: /" $EXE.{}; grep -q "DONE errors=0 " $EXE.{}'
status=$?; rm -f $EXE $EXE.*
exit $status
