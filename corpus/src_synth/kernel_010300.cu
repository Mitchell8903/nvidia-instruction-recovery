// task: Initialize XORWOW RNG states for a grid of threads.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   seed: initial seed value
// bounds: none
// launch: 1D grid with block size of 256 threads

extern "C" __global__ void kernel_entry(long long seed) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    const int stride = blockDim.x * gridDim.x;

    unsigned long long state[2];
    for (int i = 0; i <= stride; ++i) { // Change from < to <=
        const int global_tid = tid + i;
        if (global_tid < blockDim.x * gridDim.x) {
            // Initialize XORWOW RNG state
            state[0] = seed + global_tid;
            state[1] = global_tid * 6364136223846793005ULL;

            // Store the state for further use (e.g., in another kernel)
        }
    }

    __syncthreads();
}
