#ifndef PLATFORM_SW_APP_OPERATOR_PROFILER_H_
#define PLATFORM_SW_APP_OPERATOR_PROFILER_H_

#include <stdio.h>

#include "perf.h"
#include "platform_config.h"
#include "tensorflow/lite/micro/micro_profiler_interface.h"
#include "tflm_ops.h"


class OperatorProfiler final : public tflite::MicroProfilerInterface {
 public:
  void Reset() {
    count_ = 0;
    active_ = false;
    invalid_ = false;
  }

  uint32_t BeginEvent(const char* tag) override {
    unsigned i = 0;
    while (i < count_ && stats_[i].name != tag) ++i;
    if (active_ || !tag || i == kTflmResolverOpCount) {
      invalid_ = true;
      return kTflmResolverOpCount;
    }
    if (i == count_) 
         stats_[count_++] = {tag, 0, 0};
    active_ = true;
    start_ = perf_get_mcycle64();
    return i;
  }

  void EndEvent(uint32_t handle) override {
    const uint64_t elapsed = perf_get_mcycle64() - start_;
    if (handle >= count_) return;
    active_ = false;
    ++stats_[handle].calls;
    stats_[handle].cycles += elapsed;
  }

  void Print(unsigned sample, uint64_t invoke_cycles) const {
    uint64_t measured = 0;
    for (unsigned i = 0; i < count_; ++i) measured += stats_[i].cycles;
    if (invalid_ || active_ || !count_ || measured > invoke_cycles) {
      printf("OP_PROFILE_ERROR,%u,invalid or missing TFLM events\n", sample);
      return;
    }
    for (unsigned i = 0; i < count_; ++i) 
      PrintRow(sample, stats_[i].name, stats_[i].calls, stats_[i].cycles);
    
    PrintRow(sample, "UNATTRIBUTED", 0, invoke_cycles - measured);
    PrintRow(sample, "INVOKE", 1, invoke_cycles);
  }

 private:
  static void PrintRow(unsigned sample, const char* name, unsigned calls,
                       uint64_t cycles) {
    printf("OP_PROFILE,%u,%s,%u,", sample, name, calls);
    perf_print_cycles(cycles);
    printf(",%u\n", (unsigned)PLATFORM_CLOCK_HZ);
  }

  struct Stats {
    const char* name;
    unsigned calls;
    uint64_t cycles;
  };
  Stats stats_[kTflmResolverOpCount];
  unsigned count_ = 0;
  bool active_ = false;
  bool invalid_ = false;
  uint64_t start_ = 0;
};

#endif  // PLATFORM_SW_APP_OPERATOR_PROFILER_H_
