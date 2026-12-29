// Built for AVX-512, and chosen where the processor has it.
#define WIDE 16
#define KERNEL avx512_kernel
#include "spectra/kernel.inc"
