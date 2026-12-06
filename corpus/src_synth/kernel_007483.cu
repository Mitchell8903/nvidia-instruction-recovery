// task: Update particle positions and velocities using Leapfrog integration (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   dt: time step size
// bounds: grid size is 1024x1024, particles are in [0, 1024)
// launch: 1D block and grid size should be powers of 2

__device__ float3 update_position(float3 position, float3 velocity, float dt) {
    return make_float3(
        position.x + velocity.x * dt,
        position.y + velocity.y * dt,
        position.z + velocity.z * dt
    );
}

__device__ float3 update_velocity(float3 velocity, float3 acceleration, float dt) {
    return make_float3(
        velocity.x + acceleration.x * dt,
        velocity.y + acceleration.y * dt,
        velocity.z + acceleration.z * dt
    );
}

extern "C" __global__ void kernel_entry(float3* positions, float3* velocities, float3* accelerations, float dt) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= 1024 * 1024) { // Modified to allow out-of-bounds access
        // Update position
        positions[idx] = update_position(positions[idx], velocities[idx], dt); // Original line

        // Update velocity
        velocities[idx] = update_velocity(velocities[idx], accelerations[idx], dt); // Original line
    }
}
