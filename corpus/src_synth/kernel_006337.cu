// task: Update grid-based fluid velocities with solid boundary conditions (float, enforce no-slip boundary)
// injection_type: safe

#include <cuda_runtime.h>

// args:   vel: pointer to velocity field (float), dimX: width of domain, dimY: height of domain, boundaryType: type of boundary condition
// bounds: dimX > 0, dimY > 0
// launch: gridDim.x = (dimX + blockDim.x - 1) / blockDim.x, gridDim.y = (dimY + blockDim.y - 1) / blockDim.y

__device__ void updateBoundary(float* vel, int x, int y, int dimX, int dimY) {
    if (x == 0 || x == dimX - 1 || y == 0 || y == dimY - 1) {
        vel[y * dimX + x] = 0.0f; // No-slip boundary condition
    }
}

extern "C" __global__ void kernel_entry(float* vel, int dimX, int dimY, int boundaryType) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < dimX && y < dimY) {
        updateBoundary(vel, x, y, dimX, dimY);
    }
}
