// task: Single point crossover on int8 chromosomes, utilizing shared memory for parent data.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   parents1 - input array of first parent chromosomes
//         parents2 - input array of second parent chromosomes
//         offspring - output array of resulting offspring chromosomes
//         numChromosomes - number of chromosomes to process
//         crossoverPoint - single point where crossover occurs (0 <= crossoverPoint < chromosomeLength)
// bounds: parents1, parents2, and offspring are properly aligned with numChromosomes
// launch: 1 block with exactly one thread per chromosome

extern "C" __global__ void kernel_entry(const int8_t* parents1, const int8_t* parents2, int8_t* offspring, int numChromosomes, int crossoverPoint) {
    const long long chromIndex = blockIdx.x;
    if (chromIndex >= numChromosomes) return;

    // Shared memory for parent chromosomes
    __shared__ int8_t parent1Shared[256];
    __shared__ int8_t parent2Shared[256];

    // Load parent data into shared memory
    const long long offset = chromIndex * 256;
    if (offset < 256) {
        parent1Shared[offset] = parents1[offset];
        parent2Shared[offset] = parents2[offset];
    }
    __syncthreads();

    // Perform single point crossover
    int8_t childValue;
    if (threadIdx.x < crossoverPoint) {
        childValue = parent1Shared[threadIdx.x];
    } else {
        childValue = parent2Shared[threadIdx.x];
    }

    // Write offspring to global memory with out-of-bounds write
    offspring[chromIndex * 256 + threadIdx.x + 1] = childValue; // Shifted by +1
}
