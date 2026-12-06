// task: Generate Bernoulli bool numbers (Xorshift32, p=0.5).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   seed: initial seed for Xorshift32
// bounds: none
// launch: grid-stride loop

__device__ unsigned xorshift32(unsigned *seed) {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 17;
    *seed ^= *seed << 5;
    return *seed;
}

extern "C" __global__ void kernel_entry(char *out, const unsigned seed) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < gridDim.x * blockDim.x) {
        unsigned local_seed = seed ^ idx;
        out[idx] = xorshift32(&local_seed) & 1 ? 'T' : 'F'; // WAW race here
    }
}
