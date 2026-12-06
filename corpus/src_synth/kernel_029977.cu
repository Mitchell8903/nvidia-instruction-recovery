// task: Coordinate point insertion for a batch of float points in a grid cell
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   x_batch: input batch of x coordinates (float)
//         y_batch: input batch of y coordinates (float)
//         z_batch: input batch of z coordinates (float)
//         cell_size: size of a grid cell (float)
//         grid_width: width of the grid in cells (int)
//         grid_height: height of the grid in cells (int)
//         grid_depth: depth of the grid in cells (int)
// bounds: x_batch, y_batch, z_batch within [0, cell_size * grid_width), 
//         [0, cell_size * grid_height), [0, cell_size * grid_depth)
// launch: 1D block, 1D grid
extern "C" __global__ void kernel_entry(float* x_batch, float* y_batch, float* z_batch,
                                        float cell_size, int grid_width, int grid_height, int grid_depth) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= blockDim.x * grid_width * grid_height * grid_depth) return;

    int x_cell = static_cast<int>(x_batch[idx] / cell_size);
    int y_cell = static_cast<int>(y_batch[idx] / cell_size);
    int z_cell = static_cast<int>(z_batch[idx] / cell_size);

    if (x_cell >= 0 && x_cell <= grid_width &&
        y_cell >= 0 && y_cell <= grid_height &&
        z_cell >= 0 && z_cell <= grid_depth) {
        // Insert point into the grid cell
        // Example: set a flag or mark the cell as occupied
        __shared__ int shared_flag[1];
        if (threadIdx.x == 0) {
            shared_flag[0] = 1;
        }
        __syncthreads();

        if (shared_flag[0]) {
            // Insertion logic here
        }
    }
}
