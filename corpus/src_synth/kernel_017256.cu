// task: Update particle attributes based on collision events (float3 particle_vel, int collision_type, float bounce_factor)
// injection_type: divergent_thread

#include <cuda_runtime.h>

struct Particle {
    float3 vel;
};

__device__ void update_particle(Particle *p, float3 new_vel) {
    p->vel = new_vel;
}

extern "C" __global__ void kernel_entry(Particle *particles, int *collision_types, float *bounce_factors, int num_particles) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_particles) return;

    int collision_type = collision_types[idx];
    float bounce_factor = bounce_factors[idx];

    float3 new_vel = particles[idx].vel;
    if (collision_type == 0) { // Reflect along x-axis
        new_vel.x *= -1 * bounce_factor;
    } else if (collision_type == 1) { // Reflect along y-axis
        new_vel.y *= -1 * bounce_factor;
    } else if (collision_type == 2) { // Reflect along z-axis
        new_vel.z *= -1 * bounce_factor;
    }

    __syncthreads();

    update_particle(particles + idx, new_vel);
}
