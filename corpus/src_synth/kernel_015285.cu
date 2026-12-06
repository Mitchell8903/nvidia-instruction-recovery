// task: Calculate `float` spin parameter for a dark matter halo.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   float* d_haloParams - pointer to array of halo parameters (mass, radius)
// bounds: assumes N halos and each halo has 2 params (mass and radius)
// launch: grid stride loop over halos, no shared memory used

__device__ float calculateSpin(float mass, float radius) {
    return (mass / radius) * 0.5f; // Simplified spin calculation
}

extern "C" __global__ void kernel_entry(float* d_haloParams, float* d_spinParams, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= N * 2) { // Change from < to <=
        long long haloIdx = idx / 2;
        float mass = d_haloParams[haloIdx * 2];
        float radius = d_haloParams[haloIdx * 2 + 1];
        d_spinParams[idx] = calculateSpin(mass, radius); // Change to d_spinParams[idx + 1]
    }
}
