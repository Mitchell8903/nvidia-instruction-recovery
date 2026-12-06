// task: Traverse uniform grid for scene primitives (float, 3D grid traversal)
// injection_type: safe

#include <cuda_runtime.h>

// args:   grid_dim: dimensions of the 3D grid
// bounds: grid indices must be non-negative and less than grid_dim
// launch: gridDim.x * blockDim.x >= grid_dim.x, gridDim.y * blockDim.y >= grid_dim.y, gridDim.z * blockDim.z >= grid_dim.z
extern "C" __global__ void kernel_entry(int32_t* grid_dim) {
    int32_t x = blockIdx.x * blockDim.x + threadIdx.x;
    int32_t y = blockIdx.y * blockDim.y + threadIdx.y;
    int32_t z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= grid_dim[0] || y >= grid_dim[1] || z >= grid_dim[2]) {
        return;
    }

    // Traverse the 3D grid
    for (int i = x; i < grid_dim[0]; i += blockDim.x * gridDim.x) {
        for (int j = y; j < grid_dim[1]; j += blockDim.y * gridDim.y) {
            for (int k = z; k < grid_dim[2]; k += blockDim.z * gridDim.z) {
                // Process the primitive at position (i, j, k)
                // Example: Perform some operation on the primitive
                __syncthreads();
            }
        }
    }

    __syncthreads();
}
