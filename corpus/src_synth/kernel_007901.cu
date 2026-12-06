// task: Generate 2D spatial hash for particles with varying cell sizes (float2)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   particles: pointer to array of particles, cell_sizes: pointer to array of cell sizes, num_particles: number of particles
// bounds: particles and cell_sizes are valid for 0 <= i < num_particles, particles[i] and cell_sizes[i] are non-negative floats
// launch: gridDim.x * blockDim.x >= num_particles

__device__ int hash(float x, float y, float cell_size) {
    return int(x / cell_size + y / cell_size * 1024);
}

extern "C" __global__ void kernel_entry(const float2* particles, const float* cell_sizes, int* grid, int num_particles) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_particles) return;

    float x = particles[idx].x;
    float y = particles[idx].y;
    float cell_size = cell_sizes[idx];

    int hash_val = hash(x, y, cell_size);
    grid[hash_val] = idx; // Removed __syncthreads()
}
