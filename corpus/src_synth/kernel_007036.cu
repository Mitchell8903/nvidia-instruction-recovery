// task: Compute a particle's potential energy contribution from 1-4 interactions (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float potential_energy(float distance) {
    return -1.0f / distance;
}

extern "C" __global__ void kernel_entry(const float* pos, const float* masses, const int* interactions, const float* distances, float* energies, int num_particles) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_particles) {
        float energy = 0.0f;
        for (int i = 0; i < 4; ++i) {
            __syncthreads(); // Missing sync here
            int interaction_idx = interactions[idx * 4 + i];
            if (interaction_idx >= 0 && interaction_idx < num_particles) {
                energy += potential_energy(distances[idx * 4 + i]);
            }
        }
        energies[idx] = energy;
    }
}
