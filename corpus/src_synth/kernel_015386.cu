// task: Update `double` SPH particle internal energy due to artificial conduction.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   particles: array of particles with positions, velocities, and energies
// bounds: particles array is at least gridDim.x * blockDim.x elements long
// launch: threads per block = 256, blocks per grid determined by number of particles

__device__ void updateEnergy(double* particles, int idx) {
    double& energy = particles[idx * 4 + 3];
    const double conductivity = 0.1;
    const double dt = 0.01;

    // Update internal energy due to artificial conduction
    if (idx > 0 && idx <= blockDim.x * gridDim.x - 1) { // <-- Change this line
        double leftEnergy = particles[(idx - 1) * 4 + 3];
        double rightEnergy = particles[(idx + 1) * 4 + 3];
        energy += conductivity * dt * (rightEnergy - leftEnergy);
    }
}

extern "C" __global__ void kernel_entry(double* particles, int numParticles) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < numParticles) {
        updateEnergy(particles, idx);
    }
}
