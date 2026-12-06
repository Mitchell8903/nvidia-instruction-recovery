// task: Update particle density with atomic accumulation for thread-safe updates (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ void update_density(float* __restrict__ density, const float* __restrict__ weights, int idx) {
    atomicAdd(&density[idx], weights[idx]);
}

extern "C" __global__ void kernel_entry(int num_particles, float* density, const float* weights) {
    int particle_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (particle_id >= num_particles) return;

    update_density(density, weights, particle_id); // Removed __syncthreads()
}
