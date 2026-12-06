// task: Convert `float` 3D position vector to `int` grid cell index.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   pos_x - float, x-coordinate of the position vector
//         pos_y - float, y-coordinate of the position vector
//         pos_z - float, z-coordinate of the position vector
// bounds: 0 <= pos_x, pos_y, pos_z < grid_size * cell_size
// launch: (grid_size * grid_size * grid_size) threads per block

extern "C" __global__ void kernel_entry(float* pos_x, float* pos_y, float* pos_z, int* indices, int grid_size, float cell_size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(grid_size) * grid_size * grid_size) return;

    float x = pos_x[idx];
    float y = pos_y[idx];
    float z = pos_z[idx];

    int cell_x = static_cast<int>(x / cell_size);
    int cell_y = static_cast<int>(y / cell_size);
    int cell_z = static_cast<int>(z / cell_size);

    if (threadIdx.x < 16) { __syncthreads(); }

    indices[idx] = cell_x + cell_y * grid_size + cell_z * grid_size * grid_size;
}
