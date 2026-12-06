// task: Assign points to grid cells for parallel point insertion (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* points, int* grid_cells, float cell_size, int num_points, int width, int height) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_points) return;

    float x = points[idx * 2];
    float y = points[idx * 2 + 1];

    int grid_x = static_cast<int>(x / cell_size);
    int grid_y = static_cast<int>(y / cell_size);

    if (grid_x >= 0 && grid_x < width && grid_y >= 0 && grid_y < height) {
        // Removed __syncthreads()
        atomicAdd(&grid_cells[grid_y * width + grid_x], 1);
    }
}
