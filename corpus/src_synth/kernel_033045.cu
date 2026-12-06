// task: Generate 32-byte random seed using Fortuna-like PRNG (global output buffer)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* out, int seed) {
    unsigned long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long offset = idx * 32;

    // Initialize the state with a simple linear congruential generator
    unsigned long long state = (unsigned long long)(seed ^ idx);

    // Fortuna-like PRNG to generate 32 bytes of randomness
    for (int i = 0; i < 8; ++i) {
        state *= 6364136223846793005ULL;
        out[offset + i * 4] = (state >> 24) & 0xFF;
        __syncthreads(); // Missing sync
        out[offset + i * 4 + 1] = (state >> 16) & 0xFF;
        out[offset + i * 4 + 2] = (state >> 8) & 0xFF;
        out[offset + i * 4 + 3] = state & 0xFF;
    }
}
