// Four classes side by side: SSE2 on x86-64, NEON on arm64.
#define WIDE 4
#define KERNEL plain_kernel
#include "spectra/kernel.inc"
