// task: Evaluate QM/MM interface forces (float, mixed precision).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   float* forces, int* atomTypes, int numAtoms
// bounds: numAtoms > 0
// launch: gridDim.x * blockDim.x >= numAtoms

__device__ void computeForce(float& fx, float& fy, float& fz) {
    // Example force computation (replace with actual QM/MM interface forces logic)
    fx = 1.0f;
    fy = 2.0f;
    fz = 3.0f;
}

extern "C" __global__ void kernel_entry(float* forces, int* atomTypes, int numAtoms) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numAtoms) return;

    float fx = 0.0f, fy = 0.0f, fz = 0.0f;
    computeForce(fx, fy, fz);

    // Removed __syncthreads() to introduce WAR race
    atomicAdd(&forces[3 * idx + 0], fx);
    atomicAdd(&forces[3 * idx + 1], fy);
    atomicAdd(&forces[3 * idx + 2], fz);
}
