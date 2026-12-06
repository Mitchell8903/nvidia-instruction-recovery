// task: 2D Red-Black Gauss-Seidel for Poisson equation, shared memory (double)
// injection_type: safe

#include <cuda_runtime.h>

// args:   u[] - input/output grid, double
// bounds: u is a 2D array with dimensions Nx x Ny, where Nx and Ny are multiples of the block size
// launch: gridDim.x = ceil(Nx / blockDim.x), gridDim.y = ceil(Ny / blockDim.y)
extern "C" __global__ void kernel_entry(double* u, long long Nx, long long Ny) {
    const int bx = blockIdx.x;
    const int by = blockIdx.y;
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;

    const long long idx = by * blockDim.y * Nx + bx * blockDim.x + ty * Ny / blockDim.y + tx;
    const long long strideX = blockDim.x * gridDim.x;
    const long long strideY = blockDim.y * gridDim.y;

    __shared__ double s_u[32][32];

    if (idx < Nx * Ny) {
        double oldU = u[idx];
        double newU = 0.0;

        // Left
        if (tx > 0) {
            newU += u[idx - 1] / 4;
        }
        // Right
        if (tx < blockDim.x - 1) {
            newU += u[idx + 1] / 4;
        }
        // Up
        if (ty > 0) {
            newU += u[idx - strideY] / 4;
        }
        // Down
        if (ty < blockDim.y - 1) {
            newU += u[idx + strideY] / 4;
        }

        s_u[ty][tx] = oldU;
        __syncthreads();

        if (tx > 0 && tx < blockDim.x - 1 && ty > 0 && ty < blockDim.y - 1) {
            double avg = (s_u[ty-1][tx] + s_u[ty+1][tx] + s_u[ty][tx-1] + s_u[ty][tx+1]) / 4;
            u[idx] = (oldU + newU + avg) / 3;
        }
    }

    __syncthreads();
}
