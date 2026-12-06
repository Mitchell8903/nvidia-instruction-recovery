// task: Propose new parameters for a population Monte Carlo method (float, adaptive importance sampling)
// injection_type: safe

#include <cuda_runtime.h>

// args:   float *particles - Particle positions
//         float *weights  - Particle weights
//         int    *indices  - Indices of particles to update
//         int     n_particles - Total number of particles
//         int     n_indices   - Number of indices to update
// bounds: n_particles > 0, n_indices > 0, indices are valid particle indices
// launch: Grid size and block size should be large enough to cover all indices efficiently

extern "C" __global__ void kernel_entry(float *particles, float *weights, int *indices, int n_particles, int n_indices) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_indices) return;

    int particle_idx = indices[idx];
    float new_weight = exp(-pow(particles[particle_idx], 2)); // Example importance sampling criterion
    weights[particle_idx] *= new_weight;
}
