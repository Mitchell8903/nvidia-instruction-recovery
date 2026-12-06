// task: Generate uniform float numbers (LFSR) per thread for simple bit patterns.
// injection_type: safe

#include <cuda_runtime.h>

// args:   seed: initial state of LFSR, taps: bitmask indicating which bits to use in feedback
// bounds: seed and taps must be positive integers, taps must have at least one bit set
// launch: any grid/block size
extern "C" __global__ void kernel_entry(unsigned int *output, unsigned int seed, unsigned int taps) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int lfsr = seed;

    for (int i = 0; i < 32; ++i) {
        output[idx * 32 + i] = lfsr & 1;
        unsigned int bit = (lfsr >> 1) ^ ((lfsr & taps) << (31 - __builtin_popcount(taps)));
        lfsr = (bit << 31) | (lfsr >> 1);
    }
}
