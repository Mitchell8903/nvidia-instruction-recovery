// task: Rebuild uniform grid for agent positions with cooperative groups for cell processing (int)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   pos: pointer to agent positions
// bounds: pos is a valid pointer, grid dimensions are known and positive
// launch: one block per cell in the grid

extern "C" __global__ void kernel_entry(int* pos, int cell_size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= cell_size * cell_size) return;

    // Calculate cell coordinates
    int cell_x = idx % cell_size;
    int cell_y = idx / cell_size;

    // Bounds check for shared memory access
    __shared__ int shared_cell[16];
    if (cell_x < 4 && cell_y < 4) {
        shared_cell[threadIdx.x * 4 + threadIdx.y] = pos[cell_y * cell_size + cell_x];
    }

    // Remove the sync thread here to introduce a RAW race
    __syncthreads();

    // Process the cell
    if (threadIdx.x == 0 && threadIdx.y == 0) {
        int value = shared_cell[0];
        for (int i = 1; i < 16; ++i) {
            value += shared_cell[i];
        }
        pos[cell_y * cell_size + cell_x] = value;
    }

    __syncthreads();
}
