// task: Compute `int` mask for ocean areas with upwelling/downwelling.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   grid_size_x, grid_size_y - dimensions of the grid
// bounds: grid_size_x and grid_size_y are positive integers
// launch: 1D or 2D grid with at least one block; blockDim.x and blockDim.y are powers of two

__device__ int calculate_mask(int elevation, int neighbor_elevation) {
    if (elevation < neighbor_elevation) {
        return 1 << 0; // upwelling
    } else if (elevation > neighbor_elevation) {
        return 1 << 1; // downwelling
    }
    return 0;
}

extern "C" __global__ void kernel_entry(int* elevation, int* mask, int grid_size_x, int grid_size_y) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < grid_size_x && y < grid_size_y) {
        long long idx = static_cast<long long>(y) * grid_size_x + x;
        int mask_val = 0;

        // Check up
        if (y > 0) {
            int neighbor_idx = idx - grid_size_x;
            mask_val |= calculate_mask(elevation[idx], elevation[neighbor_idx]);
        }

        // Remove or relocate __syncthreads() here to introduce WAR race
        // __syncthreads();

        // Check down
        if (y < grid_size_y - 1) {
            int neighbor_idx = idx + grid_size_x;
            mask_val |= calculate_mask(elevation[idx], elevation[neighbor_idx]);
        }

        // Check left
        if (x > 0) {
            int neighbor_idx = idx - 1;
            mask_val |= calculate_mask(elevation[idx], elevation[neighbor_idx]);
        }

        // Check right
        if (x < grid_size_x - 1) {
            int neighbor_idx = idx + 1;
            mask_val |= calculate_mask(elevation[idx], elevation[neighbor_idx]);
        }

        mask[idx] = mask_val;
    }
}
