// task: Initialize int population by copying a predefined set of "elite" chromosomes.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   population - output array of integers, elite - input array of integers, size - number of elements
// bounds: population and elite are at least 'size' elements long
// launch: grid-stride loop over 'size', block size must be 1 or a multiple of 'size'

__device__ void copy_elite(int* __restrict__ population, const int* __restrict__ elite, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size / 2) { // Introduce divergence by checking only half the threads
        __syncthreads();  // Barrier inside a divergent branch
        population[idx] = elite[idx];
    }
}

extern "C" __global__ void kernel_entry(int* population, const int* elite, int size) {
    copy_elite(population, elite, size);
}
