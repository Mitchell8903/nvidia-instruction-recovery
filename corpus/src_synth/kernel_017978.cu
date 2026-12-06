// task: Update 3D grid cell values using atomic floating-point additions (float, `atomicAdd`).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   grid_size - 3D dimensions of the grid (int, int, int)
// bounds: grid_size.x > 0, grid_size.y > 0, grid_size.z > 0
// launch: one block per cell

extern "C" __global__ void kernel_entry(float *grid, int grid_size_x, int grid_size_y, int grid_size_z) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= grid_size_x) {  // Change from < to <= to introduce oob_read
        long long idy = (long long)blockIdx.y * blockDim.y + threadIdx.y;
        if (idy < grid_size_y) {
            long long idz = (long long)blockIdx.z * blockDim.z + threadIdx.z;
            if (idz < grid_size_z) {
                atomicAdd(&grid[idx * grid_size_y * grid_size_z + idy * grid_size_z + idz], 1.0f);
            }
        }
    }
}
