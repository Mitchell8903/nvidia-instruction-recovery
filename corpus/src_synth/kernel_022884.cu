// task: Compute new particle velocities (half) using an adaptive inertia weight schedule.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   vel_in: input velocity array (float*), pos_in: input position array (float*),
//         vel_out: output velocity array (float*), mass_in: mass array (float*),
//         inertia_weight: inertia weight schedule (float), dt: time step (float)
// bounds: Each particle has a corresponding index in all arrays.
// launch: Launch with at least one block and enough threads to cover all particles.

__device__ float compute_distance(float pos1, float pos2) {
    return fmaxf(fabsf(pos1 - pos2), 1e-6f);
}

extern "C" __global__ void kernel_entry(
    float* vel_in, float* pos_in, float* vel_out,
    const float* mass_in, float inertia_weight, float dt
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < gridDim.x * blockDim.x) {
        float current_vel = vel_in[idx];
        float new_vel1 = current_vel + inertia_weight * dt / mass_in[idx] * compute_distance(pos_in[idx], 0.0f);
        float new_vel2 = current_vel + inertia_weight * dt / mass_in[idx] * compute_distance(pos_in[idx], 1.0f);
        
        // Bounds check for velocity
        new_vel1 = fminf(fmaxf(new_vel1, -1000.0f), 1000.0f);
        new_vel2 = fminf(fmaxf(new_vel2, -1000.0f), 1000.0f);
        
        vel_out[idx] = new_vel1; // Race condition here
    }
}
