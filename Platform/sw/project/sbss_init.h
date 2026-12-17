#ifndef AAML_SBSS_INIT_H_
#define AAML_SBSS_INIT_H_

// Zeroes the small zero-initialized variables that the platform never clears.
//
// The compiler places zero-initialized variables of 8 bytes or less in .sbss.
// The linker script puts .sbss after __bss_end, so crt0's clear loop skips it,
// and the script has no .init_array, so a C++ constructor cannot do it either.
// These variables therefore start with whatever the DDR held at power-up. In
// this build they are the C library's malloc tuning and statistics, errno,
// libm's error-handling mode, TFLM's error reporter pointer and the model
// profile's counters.
//
// The one that shows: __malloc_top_pad. With a large garbage value every
// malloc() that needs more heap fails, and printf("%f") (which allocates)
// prints "0." followed by NUL bytes instead of the digits.
//
// None of them holds state that would be lost by zeroing it later, so this
// is called at the start of the inference, before the first float is printed.
void ClearSmallBss();

#endif
