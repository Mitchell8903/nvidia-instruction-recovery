// task: Sequential construct crossover for permutation chromosomes, building child from fragments.
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    char* parent1,
    char* parent2,
    char* child,
    int* crossovers,
    int num_crossovers,
    int chromosome_size
) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= chromosome_size) return;

    __shared__ char shared_parent1[256];
    __shared__ char shared_parent2[256];

    // Load fragments into shared memory
    int fragment_start = crossovers[tid] * 2;
    int fragment_end = fragment_start + 2;
    if (fragment_start < num_crossovers) {
        shared_parent1[threadIdx.x % 256] = parent1[fragment_start];
        shared_parent2[threadIdx.x % 256] = parent2[fragment_start];
    }
    __syncthreads();

    // Construct child
    if (threadIdx.x < fragment_end && fragment_end <= num_crossovers) {
        child[tid] = shared_parent1[threadIdx.x % 256];
    } else {
        child[tid] = shared_parent2[threadIdx.x % 256];
    }
}
