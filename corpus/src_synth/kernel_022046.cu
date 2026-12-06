// task: Initialize float population with values derived from a permutation of indices.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   population: output array, n: size of population
// bounds: n > 0
// launch: grid-stride loop

extern "C" __global__ void kernel_entry(float* population, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Initialize with a permutation of indices
    population[idx] = static_cast<float>(idx);

    if (threadIdx.x % 2 == 0) __syncthreads();
}
