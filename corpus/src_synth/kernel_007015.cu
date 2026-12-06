// task: Perform block-wise neighbor list generation with shared memory caching of cell neighbors (int)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   positions: float4* - Positions of particles
//        cell_size: float - Size of each cell in the grid
//        num_particles: int - Number of particles
// bounds: positions is a valid pointer to num_particles * 4 floats
// launch: gridDim.x = ceil(num_particles / blockDim.x), blockDim.x >= 1

extern "C" __global__ void kernel_entry(float4* positions, float cell_size, int num_particles) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_particles) return;

    const int cell_idx = (int)(positions[idx].x / cell_size);
    extern __shared__ int shared_cells[];
    int* my_shared_cell = &shared_cells[threadIdx.x];

    // Load cell index into shared memory
    *my_shared_cell = cell_idx;
    __syncthreads();

    // Count neighbors in the same cell
    int neighbor_count = 0;
    for (int i = 0; i < blockDim.x; ++i) {
        if (threadIdx.x != i && my_shared_cell[i] == cell_idx) {
            neighbor_count++;
        }
    }

    // Store result in global memory (simplified, assuming a small number of neighbors)
    extern __shared__ int neighbor_ids[];
    int* my_neighbor_ids = &neighbor_ids[threadIdx.x * 2];
    my_neighbor_ids[0] = idx;
    my_neighbor_ids[1] = neighbor_count;
    __syncthreads();

    // Write out results (simplified, assuming a small number of neighbors)
    if (idx < blockDim.x) {
        int* global_neighbors = (int*)positions + num_particles * 4; // Assuming positions is extended for neighbor storage
        global_neighbors[idx] = my_neighbor_ids[0];
        global_neighbors[idx] = my_neighbor_ids[1]; // Injected WAW data race here
    }
}
