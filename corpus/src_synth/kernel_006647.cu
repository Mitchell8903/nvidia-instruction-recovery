// task: SPH kernel normalization constant calculation (float, per particle).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   nParticles: number of particles in simulation
// bounds: 0 <= i < nParticles
// launch: 1 block with any number of threads

__device__ float calcKernelNormalizationConstant(float h) {
    return 1.0f / (4.0f * M_PI * h * h);
}

extern "C" __global__ void kernel_entry(int nParticles, const float* h_values, float* normalizationConstants) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nParticles) return;

    float h = h_values[idx];
    normalizationConstants[idx] = calcKernelNormalizationConstant(h);
    normalizationConstants[idx + 1] = 0.0f; // Out-of-bounds write
}
