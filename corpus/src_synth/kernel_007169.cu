// task: Update ghost cells with periodic boundary conditions (float, in-place)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input float array of size N, ghost cell indices i, j, k
// bounds: 0 <= i < grid dim x, 0 <= j < grid dim y, 0 <= k < grid dim z
// launch: (grid_dim.x + 2, grid_dim.y, grid_dim.z)

__device__ float periodic_boundary(float* data, int x, int y, int z, int N) {
    int idx = (x + y * N + z * N * N) % N;
    if (idx < 0) idx += N;
    return data[idx];
}

extern "C" __global__ void kernel_entry(float* input, int i, int j, int k, int N) {
    int grid_dim_x = gridDim.x - 2;
    int grid_dim_y = gridDim.y;
    int grid_dim_z = gridDim.z;

    int x = blockIdx.x * blockDim.x + threadIdx.x + 1; // Add 1 to account for ghost cell
    int y = blockIdx.y * blockDim.y + threadIdx.y + 1; // Add 1 to account for ghost cell
    int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x < grid_dim_x && y < grid_dim_y && z < grid_dim_z) {
        int idx = x * N + y * N * N + z * N * N * N;
        input[idx] += periodic_boundary(input, i, j, k, N); // Remove atomicAdd and replace with plain write
    }
}
