// task: Compute `double` atmospheric vertical velocity from horizontal divergence.
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    double* u, double* v, double* dudx, double* dvdy,
    int nx, int ny)
{
    const long long ix = blockIdx.x * blockDim.x + threadIdx.x;
    const long long iy = blockIdx.y * blockDim.y + threadIdx.y;

    if (ix < 1 || ix >= nx-1 || iy < 1 || iy >= ny-1) return;

    const double dxu = u[ix+1] - u[ix];
    const double dvv = v[iy+1] - v[iy];

    dudx[iy*nx + ix] = (dxu + dvv) * 0.5;
    dvdy[iy*nx + ix + 1] = (dvv - dxu) * 0.5; // OOB write
}
