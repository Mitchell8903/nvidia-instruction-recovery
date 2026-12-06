// task: Initialize bitstring population by concatenating random segments from a global pool.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   bitstringPool - global char array of pre-initialized bitstrings
//         population  - output char array to hold the initialized population
//         popSize     - number of bitstrings in the population
//         poolSize    - number of bitstrings in the pool
// bounds: popSize <= 1024, poolSize > 0
// launch: grid-stride loop with block size at least popSize

extern "C" __global__ void kernel_entry(char* bitstringPool, char* population, int popSize, int poolSize) {
    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= popSize) return;

    // Randomly select a starting index and length from the pool
    int startIdx = __mul24(threadIdx.y, poolSize) + tid % poolSize;
    int len = 1 + tid % (poolSize - 1); // Length between 1 and poolSize-1

    // Ensure bounds on indices
    if (startIdx + len > poolSize) return;

    // Introduce barrier divergence
    if (threadIdx.x < 512) {
        __syncthreads();
    }

    // Copy the segment from the pool to the population
    for (int i = 0; i < len; ++i) {
        population[tid * len + i] = bitstringPool[startIdx + i];
    }
}
