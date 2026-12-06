// task: 3D FDK backprojection, nearest neighbor interpolation, float, global memory
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   src_data: input volume data, dest_data: output projection data, grid_dim: dimensions of the grid
// bounds: src_data is assumed to be a 3D array with dimensions [x_size, y_size, z_size]
// launch: each thread processes one voxel in the output projection data
extern "C" __global__ void kernel_entry(float* src_data, float* dest_data, int x_size, int y_size, int z_size) {
    // Calculate global index
    long long idx = (blockIdx.z * gridDim.y + blockIdx.y) * blockDim.x + threadIdx.x;
    if (idx >= x_size * y_size * z_size) return;

    // Extract 3D coordinates
    int x = static_cast<int>(idx % x_size);
    int y = static_cast<int>((idx / x_size) % y_size);
    int z = static_cast<int>(idx / (x_size * y_size));

    // Perform nearest neighbor interpolation
    if (x >= 0 && x < x_size - 1 && y >= 0 && y < y_size - 1 && z >= 0 && z < z_size - 1) {
        dest_data[idx] = src_data[(z + 1) * x_size * y_size + (y + 1) * x_size + (x + 1)];
    } else {
        dest_data[idx] = 0.0f;
    }
}
