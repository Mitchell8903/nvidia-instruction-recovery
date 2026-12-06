// task: Calculate new particle velocities (float) with randomly chosen acceleration coefficients for each particle.
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* velocities, float* accelerations, int numParticles) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Remove bounds check
    if (idx <= numParticles) {  // Change '<' to '<='
        velocities[idx] += accelerations[idx];  // Shift write index by +1
    }
}
