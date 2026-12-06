// task: Determine if an ant has completed its tour (boolean flag).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   grid_size - total number of cells in the grid
// bounds: grid_size > 0
// launch: grid_size is power of two for simplicity, block_size can be any positive integer
extern "C" __global__ void kernel_entry(int* visited_cells, int grid_size, bool* has_completed_tour) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int total_threads = blockDim.x * gridDim.x;

    // Removed the if (tid == 0 && bid == 0) guard
    *has_completed_tour = true;

    __shared__ bool shared_has_completed_tour;
    if (tid == 0) {
        shared_has_completed_tour = *has_completed_tour;
    }
    __syncthreads();

    for (int i = tid; i < grid_size; i += total_threads) {
        if (!visited_cells[i]) {
            shared_has_completed_tour = false;
            break;
        }
    }

    __syncthreads();
    if (tid == 0) {
        *has_completed_tour = shared_has_completed_tour;
    }
}
