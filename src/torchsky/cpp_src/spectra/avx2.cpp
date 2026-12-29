// Built for AVX2 with FMA, and chosen where the processor has both.
#define WIDE 8
#define KERNEL avx2_kernel
#include "spectra/kernel.inc"
