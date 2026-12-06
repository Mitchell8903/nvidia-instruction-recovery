// task: Compute `float` atmospheric pressure tendency from horizontal divergence.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   u: horizontal velocity in x-direction, v: horizontal velocity in y-direction, dx: grid spacing in x-direction, dy: grid spacing in y-direction
// bounds: u, v are valid for 1 <= i <= grid_x-2 and 1 <= j <= grid_y-2
// launch: (grid_x+1)/block_size_x, (grid_y+1)/block_size_y, 1

__device__ float divergence(float u, float v, float dx, float dy) {
    return (u - u * dx / 2.0f + v * dy / 2.0f);
}

extern "C" __global__ void kernel_entry(float* pressure_tendency, const float* u, const float* v, float dx, float dy, int grid_x, int grid_y) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i > 0 && i < grid_x - 1 && j > 0 && j < grid_y - 1) {
        float div = divergence(u[i + j * grid_x], v[(i + 1) + j * grid_x], dx, dy);
        pressure_tendency[i + j * grid_x + 1] = div; // Out-of-bounds write
    }
}
