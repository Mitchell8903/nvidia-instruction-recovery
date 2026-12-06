// task: Calculate new particle velocities (float) with particle-specific inertia weights.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   vel_out     : output velocity array (float*), [n_particles]
//         vel_in      : input velocity array (const float*), [n_particles]
//         inertia     : inertia weights array (const float*), [n_particles]
// bounds: n_particles >= 1
// launch: grid-stride loop, block size multiple of 32

__device__ void update_velocity(float& vel_out, const float& vel_in, const float& inertia) {
    if (vel_out < -1.0f || vel_out > 1.0f) vel_out = 0.5f * (vel_in + vel_out);
    else vel_out += inertia * (vel_in - vel_out);
}

extern "C" __global__ void kernel_entry(float* vel_out, const float* vel_in, const float* inertia, int n_particles) {
    int particle_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (particle_id >= n_particles) return;

    update_velocity(vel_out[particle_id], vel_in[particle_id], inertia[particle_id]);
}
