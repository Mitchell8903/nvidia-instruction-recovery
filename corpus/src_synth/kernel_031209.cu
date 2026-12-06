// task: Compute 7-point stencil pressure residual (double)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    double *pressure,
    const double *u,
    const double *v,
    int nx, int ny)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 1 || x >= nx - 1 || y < 1 || y >= ny) {
        return;
    }

    double res = (
        pressure[(y - 1) * nx + x] -
        2.0 * pressure[y * nx + x] +
        pressure[(y + 1) * nx + x]) * 0.5 +
       (
        pressure[y * nx + (x - 1)] -
        2.0 * pressure[y * nx + x] +
        pressure[y * nx + (x + 1)]) * 0.5;

    res -= u[y * nx + x];
    res -= v[y * nx + x];

    pressure[y * nx + x] = res;
}
