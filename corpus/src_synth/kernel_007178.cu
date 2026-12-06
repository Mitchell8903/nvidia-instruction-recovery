// task: Solve 2D Poisson equation using Jacobi iteration (float, shared memory tiling)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* u, float* f, int width, int height, float alpha) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ float u_s[16][17]; // 2D tile with guard cell

    int ix = threadIdx.x + 1;
    int iy = threadIdx.y + 1;

    u_s[iy][ix] = u[y * width + x];

    if (threadIdx.x == 0) {
        u_s[iy][ix - 1] = u[y * width + x - 1];
    }
    __syncthreads(); // Removed barrier here

    if (threadIdx.y == 0) {
        u_s[iy - 1][ix] = u[(y - 1) * width + x];
    }

    float laplacian = 
        u_s[iy + 1][ix] + u_s[iy - 1][ix] +
        u_s[iy][ix + 1] + u_s[iy][ix - 1] -
        4 * u_s[iy][ix];

    __syncthreads(); // Added barrier here

    u[y * width + x] = u_s[iy][ix] + alpha * laplacian - f[y * width + x];
}
