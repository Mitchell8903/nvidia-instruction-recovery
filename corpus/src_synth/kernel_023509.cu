// task: 2D explicit RK2 for Wave equation (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   u_old: input array of float values representing the solution at the previous time step
//         u_new: output array where the solution at the current time step will be stored
// bounds: 0 <= x < width, 0 <= y < height
// launch: (height+1) * (width+2) grid, (block_size_x+2) * (block_size_y+2) blocks, where block_size_x and block_size_y are powers of 2

extern "C" __global__ void kernel_entry(float* u_old, float* u_new, int width, int height, float dt, float dx, float dy) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x - 1;
    const int y = blockIdx.y * blockDim.y + threadIdx.y - 1;

    if (x < 0 || x >= width || y < 0 || y >= height) return;

    __shared__ float s_u[3][3];
    s_u[threadIdx.y][threadIdx.x] = u_old[(y * width) + x];
    __syncthreads();

    const float laplacian = (
        s_u[threadIdx.y-1][threadIdx.x+0] +
        s_u[threadIdx.y+0][threadIdx.x+1] -
        4.0f * s_u[threadIdx.y+0][threadIdx.x+0] +
        s_u[threadIdx.y+1][threadIdx.x+0] +
        s_u[threadIdx.y+0][threadIdx.x-1]
    ) / (dx * dx);

    u_new[(y * width) + x + 1] = u_old[(y * width) + x] + dt * laplacian; // Out-of-bounds write
}
