// task: Evaluate fitness of int8 chromosomes by summing their values.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   dev_chromosomes: input array of int8_t chromosomes
// bounds: dev_chromosomes points to a valid buffer of size at least gridDim.x * blockDim.x * sizeof(int8_t)
// launch: (gridDim.x, blockDim.x) launches with each thread processing one element

__device__ __forceinline__ int8_t safe_load(const int8_t* ptr, long long idx) {
    if (idx >= 0 && idx < gridDim.x * blockDim.x) {
        return ptr[idx];
    }
    return 0;
}

extern "C" __global__ void kernel_entry(int8_t* dev_chromosomes, int* dev_fitnesses) {
    const long long global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    int fitness = 0;

    for (long long i = global_idx; i < gridDim.x * blockDim.x; i += gridDim.x * blockDim.x) {
        if (threadIdx.x < 128) { // Introduce barrier divergence
            __syncthreads();
        }
        fitness += safe_load(dev_chromosomes, i);
    }

    dev_fitnesses[blockIdx.x] = fitness;
}
