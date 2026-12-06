// task: Generate random samples from a discrete uniform distribution (int)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int *out, int size, unsigned int seed) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    // Initialize random number generator state
    unsigned int local_seed = seed + idx;
    for (int i = 0; i < 5; ++i) {
        local_seed ^= local_seed << 13;
        local_seed ^= local_seed >> 17;
        local_seed ^= local_seed << 5;
    }

    // Generate random number
    unsigned int rand_num = local_seed % size;

    // Introduce barrier divergence
    if (threadIdx.x < blockDim.x / 2) {
        __syncthreads();
    }

    // Store result
    out[idx] = static_cast<int>(rand_num);
}
