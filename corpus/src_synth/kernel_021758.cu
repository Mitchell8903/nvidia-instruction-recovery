// task: Perform fast non-dominated sort for a small float population using warp primitives.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   population: array of floats representing the population to be sorted
// bounds: population size is a multiple of warp size (32)
// launch: grid-size=1, block-size=warp-size

__device__ __forceinline__ bool dominates(float a, float b) {
    return a < b;
}

extern "C" __global__ void kernel_entry(float* population) {
    unsigned int tid = threadIdx.x;
    unsigned int wid = tid / 32;

    extern __shared__ float s_pop[];

    // Load data into shared memory
    s_pop[tid] = population[wid * blockDim.x + tid];
    __syncthreads();

    // Perform warp-based non-dominated sort
    for (unsigned int stride = 16; stride > 0; stride /= 2) {
        unsigned int offset = tid - stride;
        if (offset < blockDim.x && dominates(s_pop[tid], s_pop[offset + 1])) { // oob read here
            s_pop[tid] = s_pop[offset];
        }
        __syncthreads();
    }

    // Write result back to global memory
    population[wid * blockDim.x + tid] = s_pop[tid];
}
