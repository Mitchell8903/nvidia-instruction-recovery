// task: Find nearest `float` neighbor for each particle using a uniform grid.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   particles: float* - pointer to array of particle positions (x, y)
//         n_particles: int - number of particles
// bounds: n_particles > 0
// launch: grid size = ceil(n_particles / blockDim.x), block size = any
extern "C" __global__ void kernel_entry(float* particles, int n_particles) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_particles) return;

    float px = particles[idx];
    float min_distance = 1.0e38f;
    int nearest_idx = -1;

    // Grid stride loop
    for (int i = 0; i < n_particles; ++i) {
        float dx = px - particles[i];
        if (dx < 0) dx = -dx;
        if (dx < min_distance) {
            min_distance = dx;
            nearest_idx = i;
        }
    }

    // Write result to global memory
    particles[idx] = min_distance; // Missing __syncthreads() barrier
}
