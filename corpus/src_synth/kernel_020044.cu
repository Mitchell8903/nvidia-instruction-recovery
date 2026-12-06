// task: Update grid potential with atomic forces (float, atomicAdd).
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* potentials, float* forces, int numParticles) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numParticles) return;

    // Perform grid-stride loop to ensure all particles are processed
    while (idx < numParticles) {
        atomicAdd(&potentials[idx], forces[idx]);
        idx += blockDim.x * gridDim.x;
    }
}
