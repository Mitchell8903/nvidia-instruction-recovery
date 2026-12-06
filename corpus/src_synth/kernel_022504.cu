// task: Update a block of pheromone matrix entries using tiled memory access (double).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   d_pheromones: pointer to pheromone matrix, n: size of the matrix, dt: time step for pheromone update
// bounds: n must be positive and divisible by the block size in x dimension
// launch: 1D grid with each thread updating a single entry in the pheromone matrix

__device__ double tile_update(double& local_tile, double global_value) {
    __shared__ double s_tile[32];
    int tid = threadIdx.x;
    s_tile[tid] = local_tile;
    // Removed: __syncthreads();
    s_tile[tid] += global_value * (1.0 - s_tile[tid]);
    __syncthreads();
    return s_tile[tid];
}

extern "C" __global__ void kernel_entry(double* d_pheromones, int n, double dt) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n * n) return;

    int row = idx / n;
    int col = idx % n;
    double local_tile = d_pheromones[row * n + col];
    double global_value = dt * 0.1; // Example update value

    double updated_value = tile_update(local_tile, global_value);
    d_pheromones[row * n + col] = updated_value;
}
