// task: Generate random 2D points in a square grid, distributing per block (floats).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   x_out       - output pointer for x coordinates of points (float*)
//         y_out       - output pointer for y coordinates of points (float*)
//         grid_width  - width of the grid in number of cells (int)
//         cell_size   - size of each cell in float
// bounds: grid_width > 0, cell_size > 0
// launch: grid width must be less than or equal to 1024, block width is fixed at 32
extern "C" __global__ void kernel_entry(float* x_out, float* y_out, int grid_width, float cell_size) {
    const int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= grid_width * grid_width) return;

    const int row = idx / grid_width;
    const int col = idx % grid_width;

    const float x = (col + 0.5f) * cell_size;
    const float y = (row + 0.5f) * cell_size;

    // Injected WAW data race vulnerability
    x_out[idx] = threadIdx.x;  // Replaced atomicAdd with plain write
    y_out[idx] = threadIdx.y;  // Replaced atomicExch with plain write
}
