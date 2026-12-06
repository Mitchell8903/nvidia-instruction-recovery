// task: Generate uniform float numbers (Xorshift32) and convert to int for integer division modulo N.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   seed: initial seed value
// bounds: None
// launch: Grid-stride loop; grid size >= 1, block size > 0
extern "C" __global__ void kernel_entry(unsigned int* out, unsigned int seed, unsigned int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int local_seed = seed ^ (idx << 17);
    for (; idx < N; idx += gridDim.x * blockDim.x) {
        // Xorshift32 algorithm
        local_seed ^= local_seed >> 12;
        local_seed ^= local_seed << 25;
        local_seed ^= local_seed >> 27;

        out[idx] = (int)((local_seed / (float)0xFFFFFFFFU) * N);
    }
    if (threadIdx.x < blockDim.x / 2) {
        __syncthreads();
    }
}
