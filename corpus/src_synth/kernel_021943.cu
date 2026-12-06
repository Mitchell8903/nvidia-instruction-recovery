// task: Generate random float numbers for mutation using a per-block seed.
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* output, int num_elements) {
    unsigned long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= static_cast<unsigned long long>(num_elements)) return;

    // Initialize random seed per block
    unsigned long long seed = tid + blockIdx.x * blockDim.x * gridDim.x;

    // Generate random float using xorshift128+
    for (int i = 0; i < num_elements / blockDim.x; ++i) {
        unsigned long long s[2];
        s[0] = seed;
        s[1] = seed + 123456789U;

        // xorshift128+ algorithm
        s[0] ^= s[0] >> 17;
        s[1] ^= s[1] << 7;
        s[1] ^= s[1] >> 13;
        s[0] ^= s[1];

        float rand_float = static_cast<float>(s[0]) * (1.0f / 4294967296.0f);
        output[tid + i * blockDim.x] = __float_as_int(rand_float);

        seed += 123456789U;
    }
}
