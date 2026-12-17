#include "sbss_init.h"

extern "C" {
extern char _bss_end;     // end of what crt0 clears
extern char _heap_start;  // start of the heap, right after .sbss
}

void ClearSmallBss() {
  for (volatile char* p = &_bss_end; p < &_heap_start; ++p) *p = 0;
}
