// task: Convert 3D grid index to 1D array index (int3 grid_coord, int3 grid_dims, int linear_index)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   grid_coord - coordinates in 3D grid (x, y, z)
// bounds: grid_coord is within [0, grid_dims) for each dimension
// launch: any positive grid/block size

extern "C" __global__ void kernel_entry(int3 grid_coord, int3 grid_dims, int* linear_index)
{
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;
    long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= grid_dims.x || y >= grid_dims.y || z >= grid_dims.z) {
        return;
    }

    linear_index[z * grid_dims.y * grid_dims.x + y * grid_dims.x + x] = z * grid_dims.y * grid_dims.x + y * grid_dims.x + x + threadIdx.z; // Removed atomicity and serialisation guard
}
