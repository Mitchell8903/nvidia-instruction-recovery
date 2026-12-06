// task: Convert signed distance field (SDF) to binary occupancy grid (float to int8).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   sdf_data: pointer to input SDF data, grid_width: width of the grid, grid_height: height of the grid, grid_depth: depth of the grid, output_grid: pointer to output binary occupancy grid
// bounds: grid_width, grid_height, grid_depth are positive integers
// launch: gridDim.x * blockDim.x >= grid_width, gridDim.y * blockDim.y >= grid_height, gridDim.z * blockDim.z >= grid_depth

__device__ int sdf_to_occupancy(float sdf) {
    return sdf < 0.0f ? -1 : (sdf > 0.0f);
}

extern "C" __global__ void kernel_entry(const float* sdf_data, int grid_width, int grid_height, int grid_depth, char* output_grid) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(grid_width * grid_height * grid_depth)) {
        int x = static_cast<int>(idx % grid_width);
        int y = static_cast<int>((idx / grid_width) % grid_height);
        int z = static_cast<int>(idx / (grid_width * grid_height));
        if (x < grid_width / 2) { // Introduce barrier divergence
            __syncthreads();
        }
        output_grid[idx] = static_cast<char>(sdf_to_occupancy(sdf_data[idx]));
    }
}
