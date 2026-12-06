// task: Calculate energy difference for Monte Carlo acceptance (float, shared memory for neighbors)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   d_energy_diffs: float* to store the energy differences
// bounds: n_particles is positive, n_neighbors per particle is <= 32
// launch: gridDim.x * blockDim.x >= n_particles
extern "C" __global__ void kernel_entry(float* d_energy_diffs) {
    const int n_particles = blockDim.x;
    const int n_neighbors = 32; // max neighbors per particle

    extern __shared__ float s_neighbors[];
    float my_energy = 0.0f;
    float neighbor_energy = 0.0f;

    int idx = threadIdx.x;
    if (idx < n_particles) {
        for (int i = 0; i < n_neighbors; ++i) {
            s_neighbors[i] = d_energy_diffs[idx * n_neighbors + i];
        }
        __syncthreads();

        if (threadIdx.x % 2 == 0) { // Divergent barrier
            my_energy += s_neighbors[0]; // Example energy calculation
        }

        for (int i = 1; i < n_neighbors; ++i) {
            neighbor_energy += s_neighbors[i];
        }

        // Store the result
        d_energy_diffs[idx] = my_energy - neighbor_energy;
    }
}
