// What the other bands of a cell say of each of its bands, under a mixture of kinds of
// spectra: the solves of torchsky.experimental._spectra on the CPU, with their gradient.
//
// The kernel is compiled once for every instruction set. It sees plain arrays only, so
// that no function of the standard library is compiled for an instruction set that the
// rest of the extension must not use.
#pragma once

#include <cstdint>

namespace torchsky::spectra {

// The classes of the mixture, a few side by side in every block. The classes of a block
// share the rest of their group. The first shape of a class is the same for all bands.
struct Classes {
    int bands, shapes, groups, blocks;
    const int* group;    // of every block
    const int* step;     // [block][class], its column in Cells.known
    const float* odds;   // [block][class]
    const float* mean;   // [block][band][class]
    const float* shape;  // [block][band][shape][class]
    const float* pair;   // [block][band][pair][class], the products of two shapes
    const float* lean;   // [block][band][shape][class], the mean times a shape
    const float* rest;   // [group][band]
};

struct Cells {
    const float* light;  // [cell][target][band], its log as the target would show it
    const float* noise;  // [cell][band]
    float* guess;        // [cell][target]
    float* far;          // [cell][target], the variance of the guess as a share of it
    const float* known;  // [cell][step], added to the log odds of the classes, or null
    int steps;
};

// The cotangents of the guesses and their variances, and what follows from them.
struct Gradient {
    const float *guess, *far;                 // [cell][target]
    float *light, *noise;                     // as in Cells
    float* known;                             // as in Cells, added to, or null
    float *mean, *shape, *rest, *odds;        // added to, laid out as in Classes, or null
};

struct Kernel {
    int wide;  // classes side by side
    // How many floats a thread needs to work in.
    int64_t (*room)(const Classes&, bool backward);
    void (*run)(
        const Classes&, const Cells&, const Gradient*, int64_t begin, int64_t end, float* room
    );
};

extern const Kernel plain_kernel, avx2_kernel, avx512_kernel;

// The one for this processor, or the one that TORCHSKY_CPU_ISA asks for (cpu_isa.cpp).
const Kernel& best_kernel();

}  // namespace torchsky::spectra
