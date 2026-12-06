// task: Compute partial charge distribution for atoms using Gasteiger method (float, iterative)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   float* charges - output array of charges
// bounds: charges[atom_count]
// launch: atom_count must be a multiple of blockDim.x

__device__ float calculatePartialCharge(float q, int n) {
    return q / (n + 1);
}

extern "C" __global__ void kernel_entry(float* charges, int atom_count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= atom_count) return;

    float charge = calculatePartialCharge(charges[idx], 0); // Initial guess
    for (int iter = 1; iter < 5; ++iter) { // Max 5 iterations
        __syncthreads(); // Added synchronization barrier
        charge = calculatePartialCharge(charge, iter);
    }
    charges[idx] = charge;
}
