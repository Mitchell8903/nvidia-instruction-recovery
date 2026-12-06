// task: Update velocities based on pressure corrections from IISPH/DFSPH (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   velocities: float pointer to velocity array, pressure corrections: float pointer to pressure correction array, numParticles: int number of particles
// bounds: numParticles > 0
// launch: grid stride loop, no early returns, minimal shared memory

__device__ void updateVelocity(float* velocities, const float* pressureCorrections, int index, int numParticles) {
    if (index <= numParticles) { // Injection point: out-of-bounds write
        velocities[index] += pressureCorrections[index];
    }
}

extern "C" __global__ void kernel_entry(float* d_velocities, const float* d_pressureCorrections, int numParticles) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    updateVelocity(d_velocities, d_pressureCorrections, index, numParticles);
}
