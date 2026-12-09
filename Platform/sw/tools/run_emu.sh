#!/bin/bash
# Run build/sw/main.bin in the RV32IM instruction-level emulator (no board
# needed). The NPU is a behavioural model, and the "Cycles" the firmware
# prints are retired CPU instructions, not real cycles.
#   run_emu.sh            run the TFLM menu entry ('t') on all samples
#   run_emu.sh profile    same, then print the per-function instruction profile
set -e
cd "$(dirname "$0")"
OUT=../../build/tools
mkdir -p "$OUT"
gcc -O2 -o "$OUT/rvemu" rvemu.c
if [ "$1" = profile ]; then
    "$OUT/rvemu" ../../build/sw/main.bin t "$OUT/hist.txt"
    python3 prof.py ../../build/sw/main.elf "$OUT/hist.txt" 20
else
    "$OUT/rvemu" ../../build/sw/main.bin t
fi
