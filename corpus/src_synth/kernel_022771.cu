// task: Initialize pBest fitness (int) to 0 for maximization, or max int for minimization.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   pBest - pointer to the best fitness value (int)
// bounds: pBest is a valid pointer to a single integer
// launch: 1 block, 1 thread

extern "C" __global__ void kernel_entry(int *pBest) {
    // Initialize pBest to 0 for maximization or max int for minimization
    *pBest = 0; // For maximization
}
