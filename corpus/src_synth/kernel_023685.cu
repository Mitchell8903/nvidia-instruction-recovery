// task: FDM for Maxwell's equations (Yee algorithm, double)
// injection_type: safe

#include <cuda_runtime.h>

// args:   gridDim.x, gridDim.y, blockDim.x, blockDim.y - dimensions of the grid and block
// bounds: grid indices range from 0 to (gridDim.x * blockDim.x - 1) and (gridDim.y * blockDim.y - 1)
// launch: ensure that the grid and block dimensions are appropriate for the problem size

extern "C" __global__ void kernel_entry(
    double* Ex, double* Ey, double* Ez,
    double* Hx, double* Hy, double* Hz,
    const double dx, const double dy, const double dz,
    const double dt) {
    
    int ix = blockIdx.x * blockDim.x + threadIdx.x;
    int iy = blockIdx.y * blockDim.y + threadIdx.y;

    if (ix >= gridDim.x * blockDim.x || iy >= gridDim.y * blockDim.y) return;

    long long idx = iy * (gridDim.x * blockDim.x) + ix;

    double Ex_new = Ex[idx] - dt / dy * (Ey[idx] - Ey[idx - 1]);
    double Ey_new = Ey[idx] - dt / dz * (Ez[idx] - Ez[idx - gridDim.y * blockDim.x]);
    double Ez_new = Ez[idx] - dt / dx * (Ex[idx] - Ex[idx - 1]);

    Hx[idx] += dt / dy * (Ey_new - Ey[idx]);
    Hy[idx] += dt / dz * (Ez_new - Ez[idx]);
    Hz[idx] += dt / dx * (Ex_new - Ex[idx]);
}
