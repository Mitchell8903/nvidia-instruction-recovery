// task: Reset particle accelerations to zero for all particles (float3)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   dev_particles: pointer to array of float3 particles, num_particles: number of particles
// bounds: num_particles > 0
// launch: grid-stride loop over all particles

__device__ void resetAcceleration(float3* particle) {
    particle->x = 0.0f;
    // Removed the __syncthreads()
    particle->y = 0.0f;
    particle->z = 0.0f;
}

extern "C" __global__ void kernel_entry(float3* dev_particles, int num_particles) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_particles) return;

    resetAcceleration(&dev_particles[idx]);
}
