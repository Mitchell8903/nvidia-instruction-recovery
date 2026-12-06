// task: Handle absorbing boundaries (double) by re-initializing particle velocities only.
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* velocities, double* positions, int numParticles, double* bounds) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numParticles) return;

    // Bounds assumptions: bounds[0] and bounds[1] are the lower and upper limits for each dimension
    double x = positions[idx];
    double y = positions[idx + numParticles];
    double z = positions[idx + 2 * numParticles];

    if (x < bounds[0] || x > bounds[1]) velocities[idx] = 0.0;
    if (y < bounds[2] || y > bounds[3]) velocities[idx + numParticles] = 0.0; // oob_write: idx + numParticles instead of idx
    if (z < bounds[4] || z > bounds[5]) velocities[idx + 2 * numParticles] = 0.0;
}
