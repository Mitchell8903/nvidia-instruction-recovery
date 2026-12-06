// task: Initialize gBest fitness (int) for binary PSO to target value.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   d_gBest: pointer to global best fitness (int)
// bounds: grid size should be 1, block size should be 1
// launch: one thread
extern "C" __global__ void kernel_entry(int* d_gBest) {
    // Ensure the thread is within bounds
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        *d_gBest = 0; // Initialize gBest to target value
    }

    int tid = threadIdx.x;
    if (tid < 1) { __syncthreads(); } // Introduce barrier divergence
}
