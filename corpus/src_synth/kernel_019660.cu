// task: Convert point cloud to mesh (e.g., Poisson surface reconstruction setup - dense grid operations).
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* point_cloud, char* mesh_grid, int num_points, int grid_size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_points) return;

    // Calculate the position of the point in the grid
    int x = idx % grid_size;
    int y = (idx / grid_size) % grid_size;
    int z = idx / (grid_size * grid_size);

    // Bounds check for shared memory access
    if (x < 0 || x >= grid_size || y < 0 || y >= grid_size || z < 0 || z >= grid_size) return;

    // Initialize shared memory
    __shared__ float shared_grid[16][16][16];
    int sx = threadIdx.x % 16;
    int sy = threadIdx.y % 16;
    int sz = threadIdx.z % 16;
    shared_grid[sx][sy][sz] = 0.0f;

    // Load point into shared memory
    if (sx == x % 16 && sy == y % 16 && sz == z % 16) {
        shared_grid[sx][sy][sz] = *reinterpret_cast<float*>(&point_cloud[idx]);
    }
    __syncthreads();

    // Perform mesh reconstruction using grid-stride loop
    for (int i = x - 1; i <= x + 2; ++i) {  // Off-by-one in the upper bound
        for (int j = y - 1; j <= y + 2; ++j) {
            for (int k = z - 1; k <= z + 2; ++k) {
                if (i >= 0 && i < grid_size && j >= 0 && j < grid_size && k >= 0 && k < grid_size) {
                    float value = shared_grid[(i % 16 + 16) % 16][(j % 16 + 16) % 16][(k % 16 + 16) % 16];
                    // Perform mesh reconstruction operation here
                }
            }
        }
    }

    __syncthreads();

    // Store the result back to global memory
    if (sx == x % 16 && sy == y % 16 && sz == z % 16) {
        *reinterpret_cast<float*>(&mesh_grid[idx]) = shared_grid[sx][sy][sz];
    }
}
