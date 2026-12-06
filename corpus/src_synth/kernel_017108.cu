// task: Identify overlapping grid cells for large AABBs (float3 AABB_min, AABB_max, int grid_dims)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   AABB_min - minimum coordinates of the AABB, AABB_max - maximum coordinates of the AABB, grid_dims - dimensions of the grid
// bounds: AABB_min and AABB_max are within the bounds of the grid, grid_dims is a positive integer vector
// launch: 1D grid with at least as many threads as there are grid cells in any dimension

extern "C" __global__ void kernel_entry(float3 *AABB_min, float3 *AABB_max, int3 *grid_dims) {
    long long linear_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (linear_idx >= (*grid_dims).x * (*grid_dims).y * (*grid_dims).z) {
        return;
    }

    int x = linear_idx % (*grid_dims).x;
    int y = (linear_idx / (*grid_dims).x) % (*grid_dims).y;
    int z = linear_idx / ((*grid_dims).x * (*grid_dims).y);

    __shared__ float3 shared_min[1];
    __shared__ float3 shared_max[1];

    if (threadIdx.x == 0) {
        shared_min[0] = *AABB_min;
        shared_max[0] = *AABB_max;
    }

    // Removed the sync here
    // __syncthreads();

    float3 aabb_min = shared_min[0];
    float3 aabb_max = shared_max[0];

    int overlapping_cells = 0;

    if (x >= (int)aabb_min.x && x < (int)aabb_max.x) {
        overlapping_cells += (*grid_dims).y * (*grid_dims).z;
    }
    if (y >= (int)aabb_min.y && y < (int)aabb_max.y) {
        overlapping_cells += (*grid_dims).z;
    }
    if (z >= (int)aabb_min.z && z < (int)aabb_max.z) {
        overlapping_cells++;
    }

    // Output the result (this part is not shown as it depends on how results are collected)
}
