// task: 2D finite difference for Option Pricing with variable coefficients (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   inputGrid: input grid of option values (float*), dx: spatial step size (float), dt: time step size (float)
// bounds: grid dimensions are multiples of block size, grid extent is within int limits
// launch: 1D grid with block size Bx, By

extern "C" __global__ void kernel_entry(float* inputGrid, float dx, float dt) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx > 0 && idx < gridDim.x * blockDim.x - 1 && idy > 0 && idy < gridDim.y * blockDim.y - 1) {
        float up = inputGrid[(idy + 1) * (gridDim.x * blockDim.x) + idx];
        float down = inputGrid[(idy - 1) * (gridDim.x * blockDim.x) + idx];
        float left = inputGrid[idy * (gridDim.x * blockDim.x) + (idx - 1)];
        float right = inputGrid[idy * (gridDim.x * blockDim.x) + (idx + 2)]; // OOB READ

        inputGrid[idy * (gridDim.x * blockDim.x) + idx] += dt * (
            (up - 2 * inputGrid[idy * (gridDim.x * blockDim.x) + idx] + down) / (dx * dx) +
            (right - 2 * inputGrid[idy * (gridDim.x * blockDim.x) + idx] + left) / (dx * dx)
        );
    }
}
