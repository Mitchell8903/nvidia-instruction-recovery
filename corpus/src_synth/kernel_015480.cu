// task: Update `double` ice sheet surface mass balance including melt and accumulation.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   hice: double* - input ice thickness at each grid point, size (nx * ny)
//         taux: double* - input x-component of surface stress, size (nx * ny)
//         tauy: double* - input y-component of surface stress, size (nx * ny)
//         melt: double* - output melt rate, size (nx * ny)
//         accu: double* - output accumulation rate, size (nx * ny)
//         nx: int - number of grid points in x direction
//         ny: int - number of grid points in y direction
// bounds: 0 <= i < nx and 0 <= j < ny
// launch: gridDim.x = ceil(nx / blockDim.x), gridDim.y = ceil(ny / blockDim.y)
extern "C" __global__ void kernel_entry(double* hice, double* taux, double* tauy, double* melt, double* accu, int nx, int ny) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < nx && idy < ny) {
        long long i = static_cast<long long>(idx);
        long long j = static_cast<long long>(idy);

        double hi = hice[j * nx + i];
        double tauxi = taux[j * nx + i];
        double tauyi = tauy[j * nx + i];

        // Example melt and accumulation formulas
        double melt_rate = hi * tauxi / 1000.0;
        double accum_rate = hi * tauyi / 500.0;

        melt[j * nx + i] = melt_rate; // Original line
        accu[j * nx + i + 1] = accum_rate; // Modified line: out of bounds write
    }
}
