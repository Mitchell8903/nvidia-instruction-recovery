// task: Calculate `double` precision total forces from a `float` external force field
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   forces: output double array for total forces
//         positions: input float array of particle positions
//         velocities: input float array of particle velocities
//         masses: input float array of particle masses
//         external_force_field: input float pointer to external force field data
// bounds: positions, velocities, masses arrays have N elements each
// launch: N threads per block, multiple blocks

__device__ double calculateForce(float position, float velocity, float mass, float external_force) {
    return (double)(mass * (velocity + external_force));
}

extern "C" __global__ void kernel_entry(double* forces, const float* positions, const float* velocities, const float* masses, const float* external_force_field) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    // if (idx >= N) return;  // Removed bounds check

    double force = calculateForce(positions[idx], velocities[idx], masses[idx], external_force_field[0]);
    forces[idx + 1] = force;  // Shifted write index by +1
}
