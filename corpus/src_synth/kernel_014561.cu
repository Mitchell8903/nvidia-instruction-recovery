// task: Generate uniform float numbers (Mersenne Twister MT19937) per thread to global memory.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   seed: initial seed for the random number generator
// bounds: grid size and block size must be 1, shared mem is not used
// launch: 1 thread per block

extern "C" __global__ void kernel_entry(unsigned int *out, unsigned int seed) {
    unsigned int tid = threadIdx.x;
    if (tid >= blockDim.x) return;

    // Initialize the Mersenne Twister state
    unsigned int mt[624];
    mt[0] = seed;
    for (int i = 1; i < 624; ++i) {
        mt[i] = (1812433253UL * (mt[i - 1] ^ (mt[i - 1] >> 30)) + i) & 0xFFFFFFFF;
    }

    // Generate and store the random number
    unsigned int y = mt[623];
    if (tid < 128) { __syncthreads(); } // Divergent barrier
    for (int mti = 623; mti > 0; --mti) {
        y = mt[mti] ^ (mt[mti] >> 11);
        y ^= (y << 7) & 0x9D2C5680;
        y ^= (y << 15) & 0xEFC60000;
        y ^= (y >> 18);
        mt[mti - 1] = y;
    }
    out[tid] = y;
}
