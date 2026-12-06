// task: Identify non-dominated solutions in a half precision population.
// injection_type: safe

#include <cuda_runtime.h>

// args:   float *pop - input population of size n x m
//         int *mask - output mask indicating non-dominated solutions (size n)
//         int n     - number of solutions in the population
//         int m     - number of objectives
// bounds: n > 0, m > 0
// launch: grid-stride loop with each thread handling a single solution

extern "C" __global__ void kernel_entry(float *pop, int *mask, int n, int m) {
    const long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n) return;

    mask[tid] = 1; // Assume current solution is non-dominated initially
    for (long long i = 0; i < n; ++i) {
        if (i == tid) continue;
        bool dominates = true;
        for (int j = 0; j < m; ++j) {
            if (pop[tid * m + j] > pop[i * m + j]) { // Not dominated
                dominates = false;
                break;
            }
        }
        if (dominates) {
            mask[tid] = 0; // Mark as dominated
            break;
        }
    }
}
