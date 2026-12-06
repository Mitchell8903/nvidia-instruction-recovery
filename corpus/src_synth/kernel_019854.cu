// task: Compute gradient of energy with respect to nuclear coordinates (double precision).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   dE_dR    [output] Gradient of energy with respect to nuclear coordinates
//         dR       [input] Nuclear coordinates
//         nAtoms   [input] Number of atoms
// bounds: 0 <= i < nAtoms for accessing dR[i]
// launch: blockIdx.x * blockDim.x + threadIdx.x should be less than nAtoms

__device__ double calculateEnergyGradient(double* dE_dR, const double* dR, int nAtoms) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (i >= nAtoms) return 0.0;

    // Placeholder for actual energy gradient calculation
    double grad = dR[i] * dR[i];  // Example: simple quadratic function

    // Removed __syncthreads()

    return grad;
}

extern "C" __global__ void kernel_entry(double* dE_dR, const double* dR, int nAtoms) {
    double grad = calculateEnergyGradient(dE_dR, dR, nAtoms);

    if (threadIdx.x == 0) {
        atomicAdd(&dE_dR[gridDim.x * blockDim.x + blockIdx.x], grad);
    }
}
