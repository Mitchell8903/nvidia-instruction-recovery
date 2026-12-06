// task: Generate uniform unsigned long long numbers (Xoroshiro128+) with bit manipulation for specific bit patterns.
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(unsigned long long *out, unsigned int seed1, unsigned int seed2) {
    unsigned long long x = seed1;
    unsigned long long y = seed2;

    for (unsigned int i = 0; i < blockDim.x * gridDim.x; ++i) {
        // Xoroshiro128+ algorithm
        x ^= y;
        y = (y << 55u) | (y >> 9u);
        x += y;

        __syncthreads();

        // Bit manipulation for specific bit patterns (example: setting least significant bits)
        unsigned long long result = x & 0xFFFFF; // Set the first 20 bits

        __syncthreads();

        out[i] = result;
    }
}
