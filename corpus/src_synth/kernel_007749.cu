// task: Compute and apply tensile instability correction force (float)
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float computeCorrectionForce(float localStrain) {
    // Simplified example of a tensile instability correction factor
    if (localStrain > 1.0f) {
        return -1.0f * (localStrain - 1.0f);
    }
    return 0.0f;
}

extern "C" __global__ void kernel_entry(float* strains, float* forces, int numParticles) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;

    if (index < numParticles) {
        float strain = strains[index];
        float correctionForce = computeCorrectionForce(strain);
        forces[index] += correctionForce;
    }
}
