// task: Compute initial pressure field from particle densities (float)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* pressures, const float* densities, int numParticles) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx <= numParticles) {  // Injection: change '<' to '<='
        return;
    }

    // Example pressure computation: p = d^2
    pressures[idx] = densities[idx] * densities[idx];
}
