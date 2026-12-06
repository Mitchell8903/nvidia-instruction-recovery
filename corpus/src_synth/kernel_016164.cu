// task: Perform a batched 2D Jacobi iteration for multiple independent grids (float).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   in_data - input data array, float* 
//         out_data - output data array, float*
//         grid_width - width of each grid, int
//         grid_height - height of each grid, int
// bounds: grid_width > 0, grid_height > 0
// launch: gridDim.x * blockDim.x == grid_width * grid_height
extern "C" __global__ void kernel_entry(float* in_data, float* out_data, int grid_width, int grid_height) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < grid_width * grid_height) {
        int x = idx % grid_width;
        int y = idx / grid_width;

        if (x > 0 && x < grid_width - 1 && y > 0 && y < grid_height - 1) {
            out_data[idx] = 0.25f * (in_data[idx - 1] + in_data[idx + 1] + in_data[idx - grid_width] + in_data[idx + grid_width]);
        } else {
            out_data[idx + 1] = in_data[idx]; // Vulnerability: out-of-bounds write
        }
    }
}
