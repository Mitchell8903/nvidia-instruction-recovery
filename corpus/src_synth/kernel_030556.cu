// task: CEM scatter data points to grid with interpolation (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* data, float* grid, const int* indices, const float* weights, const int num_points, const int grid_size) {
    const int point_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (point_id >= num_points) return;

    const int idx = indices[point_id];
    const float weight = weights[point_id];

    if (idx < 0 || idx >= grid_size) return;

    const int x = idx / grid_size;
    const int y = idx % grid_size;

    // Bounds check for the grid
    if (x < 0 || x >= grid_size || y < 0 || y >= grid_size) return;

    float val = data[point_id];

    // Interpolation logic
    const float dx = (idx + 1.5f - 0.5f * (grid_size % 2)) / grid_size;
    const float dy = (idx + 1.5f - 0.5f * (grid_size % 2)) / grid_size;

    const int x_floor = static_cast<int>(dx);
    const int y_floor = static_cast<int>(dy);

    const float dx_frac = dx - x_floor;
    const float dy_frac = dy - y_floor;

    const float v11 = grid[x_floor * grid_size + y_floor];
    const float v21 = grid[(x_floor + 1) * grid_size + y_floor];
    const float v12 = grid[x_floor * grid_size + (y_floor + 1)];
    const float v22 = grid[(x_floor + 1) * grid_size + (y_floor + 1)];

    const float interpolated_val = 
        (1.0f - dx_frac) * ((1.0f - dy_frac) * v11 + dy_frac * v12) +
        dx_frac * ((1.0f - dy_frac) * v21 + dy_frac * v22);

    if (threadIdx.x % 2 == 0) { __syncthreads(); }
    atomicAdd(&grid[idx], weight * interpolated_val);
}
