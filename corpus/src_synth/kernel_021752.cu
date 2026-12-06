// task: Filter population to keep only non-dominated int individuals.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   population[] - input/output array of int individuals
// bounds: 0 <= idx < N, where N is the number of individuals
// launch: at least one block with enough threads to cover all individuals

__device__ bool dominates(int a, int b) {
    return a > b;
}

extern "C" __global__ void kernel_entry(int* population, int N) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= N) {
        return;
    }

    for (long long j = 0; j < N; ++j) {
        if (dominates(population[j], population[idx])) {
            return;
        }
    }

    __syncthreads();

    if (threadIdx.x % 2 == 0) { // divergent barrier
        __syncthreads();
    }

    population[idx] = -population[idx];
}
