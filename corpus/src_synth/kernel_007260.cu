// task: Calculate cell-centered pressure from velocity field (pressure projection, float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   velx: pointer to x-component of velocity field
//         vely: pointer to y-component of velocity field
//         press: pointer to pressure field
// bounds: 2D grid, each thread operates on a single cell
// launch: gridDim.x * blockDim.x = number of cells in x direction
//         gridDim.y * blockDim.y = number of cells in y direction
extern "C" __global__ void kernel_entry(const float* velx, const float* vely, float* press)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i >= gridDim.x || j >= gridDim.y) return;

    __shared__ float s_velx[16], s_vely[16];
    __shared__ float s_press[16];

    const int offset = i + j * gridDim.x;
    s_velx[threadIdx.x] = velx[offset];
    s_vely[threadIdx.y] = vely[offset];
    __syncthreads();

    if (threadIdx.x < 15 && threadIdx.y < 15) {
        float p = s_velx[threadIdx.x + 1] - s_velx[threadIdx.x] +
                  s_vely[threadIdx.y] - s_vely[threadIdx.y + 1];
        s_press[0] = p;  // Removed the index to introduce WAW race
    }
    __syncthreads();

    if (threadIdx.x == 0 && threadIdx.y == 0) {
        press[offset] = s_press[0];
    }
}
