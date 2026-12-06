// task: Reset particle accelerations to zero before force accumulation (float3)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   particles: pointer to array of float3 particles, num_particles: number of particles
// bounds: num_particles > 0
// launch: grid-stride loop over particles

__device__ void reset_acceleration(float3* particle, int idx) {
    __syncthreads();
    particle[idx].x = 0.0f;
    particle[idx].y = 0.0f;
    particle[idx].z = 0.0f;
}

extern "C" __global__ void kernel_entry(float3* particles, int num_particles) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(num_particles)) {
        reset_acceleration(particles, static_cast<int>(idx));
    }
}
