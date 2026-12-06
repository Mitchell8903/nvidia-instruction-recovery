// task: 2D Red-Black Gauss-Seidel for Poisson equation, shared memory (float)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* u, float* b, int nx, int ny, float dx2_inv) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i < 1 || i >= nx - 1 || j < 1 || j >= ny - 1) return;

    __shared__ float u_sh[2][3];
    u_sh[threadIdx.y + 1][threadIdx.x + 1] = u[j * nx + i];

    if (threadIdx.x > 0 && threadIdx.x < blockDim.x - 1 && threadIdx.y > 0 && threadIdx.y < blockDim.y - 1) {
        __syncthreads();
        float u_new = 0.25f * (u_sh[threadIdx.y][threadIdx.x + 1] + u_sh[threadIdx.y + 2][threadIdx.x + 1] +
                              u_sh[threadIdx.y + 1][threadIdx.x] + u_sh[threadIdx.y + 1][threadIdx.x + 2]) - dx2_inv * b[j * nx + i];
        __syncthreads();
        u_sh[threadIdx.y + 1][threadIdx.x + 1] = u_new;
    }

    __syncthreads();
    if (i == threadIdx.x + 1 && j == threadIdx.y + 1) {
        u[j * nx + i] = u_sh[threadIdx.y + 1][threadIdx.x + 1];
    }
}
