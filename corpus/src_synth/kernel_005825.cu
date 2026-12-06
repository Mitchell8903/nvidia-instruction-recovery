// task: Generic cryptographic key generation (seed based, simple PRNG)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   seed: 64-bit seed for the PRNG
// bounds: seed must be a valid 64-bit unsigned integer
// launch: grid-stride loop, no bound checks needed

extern "C" __global__ void kernel_entry(unsigned long long* output, unsigned long long seed) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long local_seed = seed ^ (idx << 12);
    
    for (int i = 0; i < 8; ++i) {
        if (threadIdx.x % 2 == 0) { __syncthreads(); }
        local_seed ^= (local_seed >> 33) | (local_seed << 33);
        local_seed *= 0xff5e6edd1d6a7169ULL;
        output[idx * 8 + i] = local_seed;
    }
}
