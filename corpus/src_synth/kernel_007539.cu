// task: Compute particle smoothing length adaptation based on local density (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* densities, float* smoothing_lengths, int num_particles) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_particles) return;

    // Compute local density around the particle
    float local_density = 0.0f;
    for (int i = -1; i <= 1; ++i) {
        int neighbor_idx = idx + i;
        if (neighbor_idx >= 0 && neighbor_idx < num_particles) {
            local_density += densities[neighbor_idx];
        }
    }

    // Adapt smoothing length based on local density
    float new_smoothing_length = local_density * 0.1f; // Example adaptation formula

    // Remove the synchronization barrier to introduce a WAR race
    // __syncthreads();

    // Write adapted smoothing length to global memory
    smoothing_lengths[idx] = new_smoothing_length;
}
