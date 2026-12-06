// task: Perform a warp-level reduction of fitness values (float) for a block.
// injection_type: safe

#include <cuda_runtime.h>

// args:   float *fitnesses - pointer to input fitness values
// bounds: none, assumes blockDim.x is power of 2
// launch: grid-stride loop with varying thread counts

extern "C" __global__ void kernel_entry(float *fitnesses) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    float local_sum = fitnesses[idx];

    // Warp-level reduction
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            local_sum += fitnesses[idx + s];
        }
        __syncthreads();
    }

    // Write result for this block to global memory
    if (threadIdx.x == 0) {
        fitnesses[blockIdx.x] = local_sum;
    }
}
