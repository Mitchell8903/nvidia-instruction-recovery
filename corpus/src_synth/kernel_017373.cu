// task: Convert 1D array index to 3D grid index (int linear_index, int3 grid_dims, int3 grid_coord)
// injection_type: oob_read

// args:   linear_index - The linear index in a 1D array.
// bounds: linear_index must be within [0, grid_dims.x * grid_dims.y * grid_dims.z).
// launch: Must handle any valid grid and block configuration.

#include <cuda_runtime.h>

__device__ int3 index_to_3d(int linear_index, int3 grid_dims) {
    int3 grid_coord;
    grid_coord.x = linear_index % grid_dims.x; // Out-of-bounds READ here
    linear_index /= grid_dims.x;
    grid_coord.y = linear_index % grid_dims.y;
    grid_coord.z = linear_index / grid_dims.y;
    return grid_coord;
}

extern "C" __global__ void kernel_entry(int linear_index, int3 grid_dims) {
    int3 grid_coord = index_to_3d(linear_index, grid_dims);
    // Perform operations using grid_coord
}
