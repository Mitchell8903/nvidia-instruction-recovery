// task: Determine grid cell states (e.g., oil-filled, water-filled, gas-filled) (int8)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   state_map: output grid cell states, grid_dims: dimensions of the grid, fluid_level: fluid level height
// bounds: grid_dims[0] > 0, grid_dims[1] > 0, grid_dims[2] > 0, fluid_level > 0 and <= grid_dims[1]
// launch: one block per row, threads per block = grid_dims[2]

__device__ int8_t get_cell_state(int8_t* height_map, int x, int y, int z, int width, int depth) {
    if (y < height_map[x * depth + z]) {
        return 1; // oil-filled
    } else if (y == height_map[x * depth + z]) {
        return 0; // water-filled
    } else {
        return -1; // gas-filled
    }
}

extern "C" __global__ void kernel_entry(int8_t* state_map, int8_t* height_map, int32_t grid_dims[3], float fluid_level) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= grid_dims[0]) return;

    for (int z = 0; z < grid_dims[2]; ++z) {
        __threadfence(); // Move this fence to after the write
        state_map[x * grid_dims[2] + z] = get_cell_state(height_map, x, fluid_level * grid_dims[1], z, grid_dims[0], grid_dims[2]);
    }
}
