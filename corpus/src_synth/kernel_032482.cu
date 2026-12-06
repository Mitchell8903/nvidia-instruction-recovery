// task: Particle position update (float, velocity Verlet, in-place)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   pos:       [in-out] particle positions
//         vel:       [in-out] particle velocities
//         acc:       [in]     particle accelerations
//         mass_inv:  [in]     inverse masses of particles
//         dt:        [in]     time step
// bounds: pos, vel, acc, mass_inv have the same size
// launch: one block per particle

extern "C" __global__ void kernel_entry(float* pos, float* vel, const float* acc, const float* mass_inv, float dt) {
    long long idx = blockIdx.x;

    // Ensure bounds are not violated
    if (idx >= gridDim.x) return;

    // Load shared memory for read/write efficiency
    __shared__ float shared_pos[1];
    __shared__ float shared_vel[1];
    __shared__ float shared_acc[1];
    __shared__ float shared_mass_inv[1];

    // Load data into shared memory
    shared_pos[0] = pos[idx];
    shared_vel[0] = vel[idx];
    shared_acc[0] = acc[idx];
    shared_mass_inv[0] = mass_inv[idx];

    // Apply velocity Verlet update
    float new_pos = 2 * shared_pos[0] - shared_pos[0] + dt * (dt * shared_acc[0]);
    float new_vel = shared_vel[0] + dt * shared_acc[0];

    // Store updated data back to global memory
    pos[idx] = new_pos;
    vel[idx] = new_vel;
}
