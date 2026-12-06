// task: Generate uniform float numbers (Xorshift64*) per thread to global memory.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   seed - initial seed value for Xorshift64* generator
// bounds: none
// launch: threads_per_block > 0, blocks_per_grid >= 1

extern "C" __global__ void kernel_entry(unsigned long long *output, unsigned long long seed) {
    // Initialize shared memory
    extern __shared__ unsigned long long s_seed[];

    int tid = threadIdx.x;
    int bid = blockIdx.x;

    if (tid == 0) {
        s_seed[tid] = seed + bid * blockDim.x;
    }
    __syncthreads();

    for (; tid < gridDim.x * blockDim.x; tid += blockDim.x * gridDim.x) {
        unsigned long long x = s_seed[tid];
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        s_seed[tid] = x;

        if (tid < gridDim.x * blockDim.x - 1) {
            output[tid] = x;
        }
    }

    if (tid % 2 == 0) { __syncthreads(); } // Divergent barrier
}
