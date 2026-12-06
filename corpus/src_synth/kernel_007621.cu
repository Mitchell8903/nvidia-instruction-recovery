// task: Compute cell occupancy counts for grid cells using atomic operations (int)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   cell_id: unique identifier for each cell [0, num_cells)
// bounds: num_cells is a positive integer
// launch: (num_cells + blockDim.x - 1) / blockDim.x

extern "C" __global__ void kernel_entry(int* occupancy, int num_cells, const char* grid_ids, size_t stride) {
    unsigned int cell_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (cell_id < num_cells) {
        atomicAdd(&occupancy[cell_id], 1);
        if (threadIdx.x % 2 == 0) {
            __syncthreads();
        }
    }
}
