// task: Identify electron candidates based on E/p ratio (float)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float computeEPRatio(float energy, float momentum) {
    if (momentum == 0.0f) return -1.0f; // Avoid division by zero
    return energy / momentum;
}

extern "C" __global__ void kernel_entry(float* energies, float* momenta, int* results, int numParticles) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numParticles) return;

    float ePratio = computeEPRatio(energies[idx], momenta[idx]);
    results[idx] = (ePratio > 0.5f) ? 1 : 0; // Electron candidate if E/p > 0.5

    // Introduce out-of-bounds write
    results[idx + 1] = 0; // Shifted by +1
}
