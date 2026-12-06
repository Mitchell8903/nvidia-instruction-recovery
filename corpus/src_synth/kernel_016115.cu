// task: Apply gradient boundary condition for a chemical species flux (float).
// injection_type: safe

// args:   float *flux, int nx, int ny
// bounds: 0 <= x < nx, 0 <= y < ny
// launch: (nx+31)/32, (ny+31)/32

#include <cuda_runtime.h>

__device__ void applyGradientBoundaryCondition(float *flux, int nx, int ny) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= 0 && x < nx && y >= 0 && y < ny) {
        if (x == 0 || x == nx - 1 || y == 0 || y == ny - 1) {
            flux[y * nx + x] = 0.0f; // Set gradient boundary condition
        }
    }
}

extern "C" __global__ void kernel_entry(float *flux, int nx, int ny) {
    applyGradientBoundaryCondition(flux, nx, ny);
}
