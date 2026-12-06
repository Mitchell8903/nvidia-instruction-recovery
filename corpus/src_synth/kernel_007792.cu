// task: Integrate positions and velocities with a specialized kernel for free surfaces (float)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* positions, float* velocities, float dt, int numParticles) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numParticles) return;

    // Integrate position and velocity
    positions[idx] += velocities[idx] * dt;
}
