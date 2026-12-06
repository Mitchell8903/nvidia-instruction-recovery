// task: Update rigid body velocities based on impulses (float, `v_new = v_old + J / m`)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float calculate_impulse(float mass, float impulse) {
    return impulse / mass;
}

extern "C" __global__ void kernel_entry(float* v_new, const float* v_old, const float* J, const float* m, int num_particles) {
    int particle_id = blockIdx.x * blockDim.x + threadIdx.x;

    if (particle_id >= num_particles) {
        return;
    }

    float impulse_per_mass = calculate_impulse(m[particle_id], J[particle_id]);
    v_new[particle_id] = impulse_per_mass;  // Removed the write-after-write by directly assigning to v_new without atomicity
}
