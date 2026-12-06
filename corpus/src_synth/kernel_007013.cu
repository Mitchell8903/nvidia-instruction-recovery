// task: Assign PME forces to particles using cubic spline interpolation (float)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* positions, float* forces, int numParticles, float* splineCoeffs) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numParticles) return;

    // Example bounds check for simplicity
    if (idx < 0 || idx >= numParticles) return;

    // Dummy computation for demonstration
    forces[idx] = positions[idx] * splineCoeffs[idx];
    forces[idx + 1] = positions[idx];  // Out-of-bounds write
}
