// task: 2D Gauss-Seidel iteration for Laplace equation (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

#define BOUNDARY_VALUE -1.0f

__device__ float calculateNewValue(float* __restrict__ u, int width, int x, int y) {
    if (x == 0 || x == width - 1 || y == 0 || y == width - 1) {
        return BOUNDARY_VALUE;
    }
    return (u[(y - 1) * width + x] + u[(y + 1) * width + x] +
            u[y * width + (x - 1)] + u[y * width + (x + 1)]) / 4.0f;
}

extern "C" __global__ void kernel_entry(float* __restrict__ u, float* __restrict__ u_new, int width) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= width) {
        return;
    }

    u_new[y * width + x] = calculateNewValue(u, width, x, y);
}
