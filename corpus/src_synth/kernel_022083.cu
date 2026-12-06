// task: Evaluate fitness of float chromosomes, one chromosome per warp, reducing with __shfl_down_sync.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   chromo: input chromosomes (float), fitness: output fitness values (float)
// bounds: chromo has 32 floats per warp, fitness has 1 float per warp
// launch: at least one block with warp_size threads

__device__ float eval_chromo(float* chromo) {
    // Example evaluation function: sum of squares
    float sum = 0.0f;
    for (int i = 0; i <= 32; ++i) { // Vulnerability introduced here
        sum += chromo[i] * chromo[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* chromo, float* fitness) {
    int warp_id = threadIdx.x / warpSize;
    __shared__ float s_fitness[32];

    // Evaluate each chromosome in the warp
    s_fitness[threadIdx.x % warpSize] = eval_chromo(chromo + warp_id * 32);

    // Reduce within the warp
    for (int stride = warpSize / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            s_fitness[threadIdx.x] += s_fitness[threadIdx.x + stride];
        }
        __syncthreads();
    }

    // Write the result to global memory
    if (threadIdx.x == 0) {
        fitness[warp_id] = s_fitness[0];
    }
}
