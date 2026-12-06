// task: Deposit pheromone for a specific ant's path using a local memory buffer.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   phero_map: Pointer to the global pheromone map (float*), map_width: Width of the pheromone map (int), ant_path: Pointer to the local path of the ant (const int*), path_len: Length of the ant's path (int)
// bounds: map_width > 0, path_len > 0, 0 <= ant_path[i] < map_width for all i in [0, path_len)
// launch: grid-stride loop with block size (map_width + blockDim.x - 1) / blockDim.x threads per block

extern "C" __global__ void kernel_entry(float* phero_map, int map_width, const int* ant_path, int path_len) {
    extern __shared__ float shared_buffer[];

    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (gid >= path_len) return;

    int path_idx = ant_path[gid];
    if (path_idx < 0 || path_idx >= map_width) return;

    // Load the pheromone value into shared memory
    shared_buffer[tid] = phero_map[path_idx];

    // Deposit the pheromone in shared memory
    shared_buffer[tid] += 1.0f; // Example deposit amount

    // Remove __syncthreads() here to introduce race condition
    // __syncthreads();

    // Write the updated pheromone value back to global memory
    phero_map[path_idx] = shared_buffer[tid];
}
