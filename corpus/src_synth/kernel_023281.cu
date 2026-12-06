// task: 2D Midpoint Rule for double 2D Gaussian (exp(-(x^2+y^2))) on a grid with global atomic sum with vector loads
// injection_type: safe

// args:   gridWidth, gridHeight, xStart, yStart, dx, dy
// bounds: none
// launch: gridDim.x * blockDim.x * gridDim.y * blockDim.y must be >= gridWidth * gridHeight
#include <cuda_runtime.h>

__device__ double gaussian(double x, double y) {
    return exp(-(x*x + y*y));
}

extern "C" __global__ void kernel_entry(const int* __restrict__ dataIn, double* __restrict__ resultOut, const int gridWidth, const int gridHeight, const double xStart, const double yStart, const double dx, const double dy) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    const long long idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < gridWidth && idy < gridHeight) {
        const double x = xStart + idx * dx;
        const double y = yStart + idy * dy;
        const double val = gaussian(x, y);
        atomicAdd(resultOut, val);
    }
}
