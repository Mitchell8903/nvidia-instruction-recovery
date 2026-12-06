// task: 3D Acoustic FDM 7-point stencil, single precision
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   in_data - input data array (char pointer to float)
//         out_data - output data array (char pointer to float)
//         grid_dim - dimensions of the grid (3 integers)
// bounds: x, y, z >= 0, <= grid_dim[i] - 1
// launch: gridDim.x * blockDim.x == grid_dim[0]
// launch: gridDim.y * blockDim.y == grid_dim[1]
// launch: gridDim.z * blockDim.z == grid_dim[2]

__device__ float stencil_value(float* data, int x, int y, int z, const int* dim) {
    return  data[(x - 1 + dim[0]) % dim[0] * dim[1] * dim[2] +
                (y - 1 + dim[1]) % dim[1] * dim[2] +
                (z - 1 + dim[2]) % dim[2]];
}

extern "C" __global__ void kernel_entry(float* in_data, float* out_data, const int* grid_dim) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x < 0 || x >= grid_dim[0] || y < 0 || y >= grid_dim[1] || z < 0 || z >= grid_dim[2]) {
        return;
    }

    float val = stencil_value(in_data, x, y, z, grid_dim);
    // Remove __syncthreads()
    out_data[x * grid_dim[1] * grid_dim[2] + y * grid_dim[2] + z] = val;  // WAR vulnerability
}
