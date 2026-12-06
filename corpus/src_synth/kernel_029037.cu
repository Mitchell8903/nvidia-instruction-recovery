// task: Build coarse 3D hash grid for point cloud (int3 coordinates, atomicCAS for cell occupancy)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* points, int num_points, int* grid, int grid_size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_points) return;

    const int x = points[idx * 3];
    const int y = points[idx * 3 + 1];
    const int z = points[idx * 3 + 2];

    // Clamp coordinates to grid bounds
    const int gx = max(0, min(grid_size - 1, (x >> 8) & ((1 << 9) - 1)));
    const int gy = max(0, min(grid_size - 1, (y >> 8) & ((1 << 9) - 1)));
    const int gz = max(0, min(grid_size - 1, (z >> 8) & ((1 << 9) - 1)));

    // AtomicCAS to mark cell occupancy
    const int cell_idx = gx + gy * grid_size + gz * grid_size * grid_size;
    atomicCAS(&grid[cell_idx], 0, 1);

    __syncthreads(); // Remove this barrier to introduce the WAR race
}
