// task: Generate uniform float2 numbers (Xorshift32, two floats per thread).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   seed: initial seed for Xorshift32
// bounds: none
// launch: grid-stride loop
extern "C" __global__ void kernel_entry(unsigned int* seed) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int local_seed = seed[idx];
    float2 result;

    for (int i = 0; i < 2; ++i) {
        local_seed ^= local_seed << 13;
        local_seed ^= local_seed >> 17;
        local_seed ^= local_seed << 5;

        result.x = __int_as_float(local_seed);
        local_seed ^= local_seed << 13;
        local_seed ^= local_seed >> 17;
        local_seed ^= local_seed << 5;

        result.y = __int_as_float(local_seed);
    }

    seed[idx] = local_seed;
    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }
}
