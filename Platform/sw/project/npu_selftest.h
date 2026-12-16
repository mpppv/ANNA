#ifndef AAML_NPU_SELFTEST_H_
#define AAML_NPU_SELFTEST_H_

// Lab menu entry: runs every NPU command on pseudo-random data and compares
// the memory it writes with a CPU reference. Prints one line before each case,
// so a command that never completes is the last line shown.
void npu_selftest(void);

#endif
