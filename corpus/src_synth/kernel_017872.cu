// task: Evaluate a robot's 2D footprint collision with an occupancy grid (int8).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   pos_x: x position of robot center (float)
//         pos_y: y position of robot center (float)
//         footprint_width: width of robot footprint (int)
//         footprint_height: height of robot footprint (int)
//         grid_width: width of the occupancy grid (int)
//         grid_height: height of the occupancy grid (int)
//         grid: pointer to the occupancy grid data (const int8_t*)
// bounds: pos_x, pos_y are within the grid boundaries
// launch: grid-stride loop over all pixels in robot's footprint

__device__ bool is_collision(float x, float y, const int8_t* grid, int grid_width) {
    int xi = static_cast<int>(x);
    int yi = static_cast<int>(y);
    if (xi < 0 || xi >= grid_width || yi < 0 || yi >= grid_width) return true;
    return grid[yi * grid_width + xi] != 0;
}

extern "C" __global__ void kernel_entry(float pos_x, float pos_y, int footprint_width, int footprint_height, int grid_width, int grid_height, const int8_t* grid) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= footprint_width * footprint_height) return;

    int xi = idx % footprint_width;
    int yi = idx / footprint_width;
    float x = pos_x - footprint_width / 2.0f + xi;
    float y = pos_y - footprint_height / 2.0f + yi;

    if (is_collision(x, y, grid, grid_width)) {
        // Collision detected
        // Set a flag or perform other actions here
        int out_index = yi * grid_width + xi + 1;  // Out-of-bounds write
        __syncthreads();  // Ensure all writes are visible before the barrier
    }
}
